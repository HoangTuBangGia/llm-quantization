"""Bốn phép đo: perplexity, tìm kim trong đống rơm, bộ nhớ cache, tốc độ.

Mọi phép đo đều cho model đọc văn bản qua KV cache theo từng khúc. Nhờ vậy, khi
thay cache gốc bằng cache nén, kết quả đo sẽ phản ánh đúng ảnh hưởng của việc nén.

`make_cache` là hàm tạo cache mới. Mặc định là DynamicCache, cache gốc không nén.
"""

import math
import time
from collections.abc import Callable

import torch
from torch import Tensor
from transformers import Cache, DynamicCache

MakeCache = Callable[[], Cache]


def read_context(model, ids: Tensor, cache, chunk: int = 512) -> Tensor:
    """Cho model đọc `ids` [1, n] theo từng khúc; trả về điểm dự đoán token kế tiếp."""
    for part in ids.split(chunk, dim=1):
        out = model(part, cache=cache, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1]


def cache_nbytes(cache) -> int:
    """Số byte của tất cả Key và Value đang lưu trong cache."""
    total = 0
    for layer in cache.layers:
        if hasattr(layer, "nbytes"):  # cache nén của ta tự biết đếm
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
    """Đọc `context` token, rồi chấm điểm dự đoán `score` token tiếp theo.

    Lặp lại trên `windows` đoạn văn khác nhau và lấy trung bình.
    """
    size = context + score
    if ids.shape[1] < size * windows:
        raise ValueError(f"Cần {size * windows} token, văn bản chỉ có {ids.shape[1]}")

    total = 0.0
    for w in range(windows):
        window = ids[:, w * size : (w + 1) * size].to(model.device)
        cache = make_cache()
        logits = [read_context(model, window[:, :context], cache)[:, None]]
        # Token cuối cùng chỉ dùng làm đáp án, không cần cho model đọc.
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
    """Giấu một mã số vào văn bản dài rồi hỏi lại. Trả về tỉ lệ trả lời đúng."""
    if ids.shape[1] < context:
        raise ValueError(f"Cần {context} token, văn bản chỉ có {ids.shape[1]}")
    rng = torch.Generator().manual_seed(0)

    def encode(text: str) -> Tensor:
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    correct = 0
    for t in range(trials):
        code = str(torch.randint(10000, 100000, (1,), generator=rng).item())
        needle = encode(f"\nThe secret code is {code}. Remember it.\n")
        question = encode("\nQuestion: What is the secret code?\nAnswer: The secret code is")
        filler_len = context - needle.shape[1] - question.shape[1]
        # Mỗi lần thử lấy một đoạn khác; hết văn bản thì quay lại từ đầu.
        begin = t * filler_len % (ids.shape[1] - filler_len + 1)
        filler = ids[:, begin : begin + filler_len]
        position = int(filler_len * (t + 0.5) / trials)  # rải đều từ đầu đến cuối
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
    """Đo số byte của cache sau khi đọc context, và tốc độ sinh token."""

    def now() -> float:
        if model.device.type == "cuda":
            torch.cuda.synchronize()  # GPU chạy ngầm, phải đợi xong mới bấm giờ
        return time.perf_counter()

    prompt = ids[:, :context].to(model.device)
    read_context(model, prompt[:, :64], make_cache())  # chạy nháp cho GPU nóng máy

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
