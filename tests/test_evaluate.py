import math

import pytest
import torch
from transformers import DynamicCache

from kvcache_quant_vi.evaluate import (
    cache_nbytes,
    memory_and_speed,
    needle_accuracy,
    perplexity,
    read_context,
)


def test_perplexity_through_cache_matches_single_pass(model, ids):
    got = perplexity(model, ids, context=64, score=40, windows=1, step=7)
    with torch.inference_mode():
        logits = model(ids[:, :104]).logits[0, 63:103]
    loss = torch.nn.functional.cross_entropy(logits, ids[0, 64:104])
    assert got == pytest.approx(math.exp(loss.item()), rel=1e-4)


def test_breaking_the_cache_changes_perplexity(model, ids):
    """If this fails, the metric ignores the cache and all compression results are void."""

    class BrokenCache(DynamicCache):
        def update(self, keys, values, *args, **kwargs):
            keys, values = super().update(keys, values, *args, **kwargs)
            return keys, torch.zeros_like(values)

    good = perplexity(model, ids, context=64, score=40, windows=1)
    broken = perplexity(model, ids, context=64, score=40, windows=1, make_cache=BrokenCache)
    assert abs(good - broken) > 1e-2


def test_cache_size_matches_formula(model, ids):
    cache = DynamicCache()
    with torch.inference_mode():
        read_context(model, ids[:, :50], cache)
    # K and V x layers x heads x head_dim x tokens x 4 bytes (float32)
    assert cache_nbytes(cache) == 2 * 2 * 2 * 8 * 50 * 4


def test_speed_is_positive(model, ids):
    assert all(v > 0 for v in memory_and_speed(model, ids, 64, new_tokens=4).values())


def test_short_text_raises(model, ids):
    with pytest.raises(ValueError):
        perplexity(model, ids, context=4096)
    with pytest.raises(ValueError):
        needle_accuracy(model, None, ids, context=4096)
