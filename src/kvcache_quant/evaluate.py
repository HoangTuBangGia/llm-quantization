"""Four measurements: perplexity, needle in a haystack, cache size and speed.

Every measurement makes the model read text through the KV cache in chunks. Replacing the
default cache with a compressed one therefore shows the real effect of compression.

`make_cache` creates a new cache. The default is DynamicCache, which is uncompressed.
"""

import math
import time
from collections.abc import Callable

import torch
from torch import Tensor
from transformers import Cache, DynamicCache

MakeCache = Callable[[], Cache]


def read_context(model, ids: Tensor, cache, chunk: int = 512) -> Tensor:
    """Feed `ids` [1, n] to the model in chunks; return the scores for the next token."""
    *earlier, last = ids.split(chunk, dim=1)
    for part in earlier:
        model(part, cache=cache, use_cache=True, logits_to_keep=1)
    return model(last, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]


def cache_nbytes(cache) -> int:
    """Size in bytes of all keys and values stored in the cache."""
    total = 0
    for layer in cache.layers:
        if hasattr(layer, "nbytes"):  # our compressed caches report their own size
            total += layer.nbytes
        else:
            total += layer.keys.nbytes + layer.values.nbytes
    return total


@torch.inference_mode()
def perplexity(
    model,
    ids: Tensor,
    context: int,
    score: int = 256,
    windows: int = 8,
    step: int = 32,
    make_cache: MakeCache = DynamicCache,
) -> float:
    """Read `context` tokens, then score the predictions of the next `score` tokens.

    Average over `windows` different passages.
    """
    size = context + score
    if ids.shape[1] < size * windows:
        raise ValueError(f"Need {size * windows} tokens, but the text has only {ids.shape[1]}")

    total = 0.0
    for w in range(windows):
        window = ids[:, w * size : (w + 1) * size].to(model.device)
        cache = make_cache()
        logits = [read_context(model, window[:, :context], cache)[:, None]]
        # The last token is only an answer, so the model does not need to read it.
        for part in window[:, context:-1].split(step, dim=1):
            logits.append(model(part, cache=cache, use_cache=True).logits)
        predicted = torch.cat(logits, dim=1)[0].float()
        answers = window[0, context:]
        total += torch.nn.functional.cross_entropy(predicted, answers).item()
    return math.exp(total / windows)


@torch.inference_mode()
def needle_accuracy(
    model,
    tokenizer,
    ids: Tensor,
    context: int,
    trials: int = 10,
    make_cache: MakeCache = DynamicCache,
) -> float:
    """Hide a code in a long text, then ask for it. Return the fraction of right answers."""
    if ids.shape[1] < context:
        raise ValueError(f"Need {context} tokens, but the text has only {ids.shape[1]}")
    rng = torch.Generator().manual_seed(0)

    def encode(text: str) -> Tensor:
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    correct = 0
    for t in range(trials):
        code = str(torch.randint(10000, 100000, (1,), generator=rng).item())
        needle = encode(f"\nThe secret code is {code}. Remember it.\n")
        question = encode("\nQuestion: What is the secret code?\nAnswer: The secret code is")
        filler_len = context - needle.shape[1] - question.shape[1]
        # Each trial uses a different passage, wrapping around at the end of the text.
        begin = t * filler_len % (ids.shape[1] - filler_len + 1)
        filler = ids[:, begin : begin + filler_len]
        position = int(filler_len * (t + 0.5) / trials)  # spread evenly from start to end
        prompt = torch.cat(
            [filler[:, :position], needle, filler[:, position:], question], dim=1
        ).to(model.device)

        cache = make_cache()
        token = read_context(model, prompt, cache).argmax(-1, keepdim=True)
        answer = [token.item()]
        for _ in range(7):
            token = read_context(model, token, cache).argmax(-1, keepdim=True)
            answer.append(token.item())
        correct += tokenizer.decode(answer).strip().startswith(code)
    return correct / trials


@torch.inference_mode()
def memory_and_speed(
    model,
    ids: Tensor,
    context: int,
    new_tokens: int = 64,
    make_cache: MakeCache = DynamicCache,
) -> dict[str, float]:
    """Measure the cache size after reading the context, and the generation speed."""

    def now() -> float:
        if model.device.type == "cuda":
            torch.cuda.synchronize()  # the GPU runs asynchronously: wait before reading the clock
        return time.perf_counter()

    prompt = ids[:, :context].to(model.device)
    read_context(model, prompt[:, :64], make_cache())  # warm up the GPU

    cache = make_cache()
    start = now()
    token = read_context(model, prompt, cache).argmax(-1, keepdim=True)
    read_done = now()
    nbytes = cache_nbytes(cache)

    write_start = now()
    for _ in range(new_tokens):
        token = read_context(model, token, cache).argmax(-1, keepdim=True)
    write_done = now()
    return {
        "cache_mib": nbytes / 2**20,
        "read_tokens_per_s": context / (read_done - start),
        "write_tokens_per_s": new_tokens / (write_done - write_start),
    }
