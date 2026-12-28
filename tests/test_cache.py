import pytest
import torch
from transformers import DynamicCache

from kvcache_quant_vi.cache import (
    PER_CHANNEL,
    PER_TOKEN,
    QuantizedLayer,
    kivi_cache,
    random_rotation,
    simple_cache,
)
from kvcache_quant_vi.evaluate import cache_nbytes, perplexity, read_context


def random_kv(tokens):
    g = torch.Generator().manual_seed(0)
    return torch.randn(1, 2, tokens, 8, generator=g), torch.randn(1, 2, tokens, 8, generator=g)


def test_layer_keeps_token_order_and_count():
    keys, values = random_kv(150)
    layer = QuantizedLayer(bits=8, group=64)
    out_keys, out_values = layer.update(keys, values)
    assert layer.get_seq_length() == 150
    assert layer.old_keys.tokens == 128
    assert torch.allclose(out_keys, keys, atol=0.03)
    assert torch.allclose(out_values, values, atol=0.03)
    assert torch.equal(out_keys[:, :, 128:], keys[:, :, 128:])  # recent part is untouched


@pytest.mark.parametrize("shared", [(), (PER_CHANNEL, PER_TOKEN)])
def test_reading_at_once_equals_token_by_token(shared):
    keys, values = random_kv(70)
    once = QuantizedLayer(2, 16, *shared)
    once_out = once.update(keys, values)
    slow = QuantizedLayer(2, 16, *shared)
    for t in range(70):
        slow_out = slow.update(keys[:, :, t : t + 1], values[:, :, t : t + 1])
    assert torch.equal(once_out[0], slow_out[0])
    assert torch.equal(once_out[1], slow_out[1])


def test_incomplete_group_matches_uncompressed_cache(model, ids):
    with torch.inference_mode():
        a = read_context(model, ids[:, :50], DynamicCache())
        b = read_context(model, ids[:, :50], simple_cache(2, group=64))
    assert torch.equal(a, b)


def test_more_bits_is_closer_to_uncompressed(model, ids):
    base = perplexity(model, ids, context=256, score=40, windows=1)

    def gap(bits):
        return abs(
            perplexity(model, ids, 256, score=40, windows=1, make_cache=lambda: simple_cache(bits))
            - base
        )

    assert gap(8) < gap(2)
    assert gap(8) < 0.01 * base


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_cache_size_shrinks_as_expected(model, ids, bits):
    full, small = DynamicCache(), simple_cache(bits)
    with torch.inference_mode():
        read_context(model, ids[:, :256], full)
        read_context(model, ids[:, :256], small)
    # The test model uses float32, so the ideal ratio is 32 / bits.
    assert 0.9 * 32 / bits < cache_nbytes(full) / cache_nbytes(small) <= 32 / bits


def test_kivi_stores_expected_number_of_scales():
    keys, values = random_kv(64)  # 1 group, 2 heads, 64 tokens, 8 channels
    layer = kivi_cache(4).layer_class_to_replicate()
    layer.update(keys, values)
    assert layer.old_keys.stored.scale.numel() == 2 * 8  # per head, per channel
    assert layer.old_values.stored.scale.numel() == 2 * 64  # per head, per token


def test_kivi_isolates_key_outlier_channel():
    keys, values = random_kv(64)
    keys[..., 3] *= 100
    others = [c for c in range(8) if c != 3]

    def error(make):
        out, _ = make(4).layer_class_to_replicate().update(keys, values)
        return (out - keys)[..., others].abs().mean()

    assert error(kivi_cache) < error(simple_cache) / 5


def test_recent_tokens_stay_in_fp16():
    keys, values = random_kv(200)
    layer = QuantizedLayer(2, 16, PER_CHANNEL, PER_TOKEN, recent=32)
    for t in range(200):
        out_keys, out_values = layer.update(keys[:, :, t : t + 1], values[:, :, t : t + 1])
        kept = min(t + 1, 32)
        assert layer.get_seq_length() == t + 1
        assert torch.equal(out_keys[:, :, -kept:], keys[:, :, t + 1 - kept : t + 1])
        assert torch.equal(out_values[:, :, -kept:], values[:, :, t + 1 - kept : t + 1])
    assert layer.old_keys.tokens == 160  # (200 - 32) rounded down to a multiple of 16


def test_values_can_use_separate_bits():
    keys, values = random_kv(64)
    layer = kivi_cache(4, value_bits=2).layer_class_to_replicate()
    layer.update(keys, values)
    assert layer.old_keys.stored.bits == 4
    assert layer.old_values.stored.bits == 2


def test_rotation_preserves_inner_products():
    """Attention only depends on inner products, so the rotation must preserve them."""
    keys, queries = random_kv(10)
    r = random_rotation(8, keys.device)
    before = queries @ keys.transpose(-1, -2)
    after = (queries @ r) @ (keys @ r).transpose(-1, -2)
    assert torch.allclose(before, after, atol=1e-4)


def test_rotation_round_trip():
    keys, values = random_kv(64)
    layer = kivi_cache(8, rotate="both").layer_class_to_replicate()
    out_keys, out_values = layer.update(keys, values)
    assert torch.allclose(out_keys, keys, atol=0.05)
    assert torch.allclose(out_values, values, atol=0.05)


def test_rotation_helps_values_with_sparse_outliers():
    _, values = random_kv(64)
    values = torch.nn.functional.pad(values, (0, 56))  # only 8 of 64 channels have large values
    values = values + 0.1 * torch.randn(values.shape, generator=torch.Generator().manual_seed(1))

    def error(rotate):
        layer = kivi_cache(2, rotate=rotate).layer_class_to_replicate()
        return (layer.update(values, values)[1] - values).pow(2).mean()

    assert error("value") < error("none")
