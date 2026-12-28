import pytest
import torch

from kvcache_quant_vi.cache import kivi_original_cache
from kvcache_quant_vi.turbo import SplitTurboKeys, TurboKeys, optimal_levels, turbo_cache

CPU = torch.device("cpu")


def random_keys(tokens, seed=0):
    return torch.randn(1, 2, tokens, 64, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_levels_are_symmetric_and_denser_near_zero(bits):
    levels, _ = optimal_levels(64, bits, CPU)
    assert len(levels) == 2**bits
    assert torch.allclose(levels, -levels.flip(0), atol=1e-4)
    gaps = levels.diff()
    if bits > 1:
        assert gaps[len(gaps) // 2] < gaps[0]


@pytest.mark.parametrize("bits", [2, 3, 4, 5])
def test_appending_in_parts_equals_all_at_once(bits):
    keys = random_keys(50)
    once, parts = TurboKeys(bits), TurboKeys(bits)
    once.append(keys)
    for piece in keys.split([1, 7, 42], dim=2):
        parts.append(piece)
    assert parts.tokens == 50
    assert torch.allclose(once.restore(), parts.restore(), atol=1e-5)


@pytest.mark.parametrize("bits", [2, 3, 4, 5])
def test_size_matches_bit_budget(bits):
    keys = random_keys(50).half()
    store = TurboKeys(bits)
    store.append(keys)
    # per vector: 64 numbers x bits, plus two FP16 norms
    assert store.nbytes == 2 * 50 * (64 * bits // 8 + 4)


def test_more_bits_is_more_accurate():
    keys = random_keys(200)

    def error(bits):
        store = TurboKeys(bits)
        store.append(keys)
        return (store.restore() - keys).pow(2).mean().item()

    assert error(5) < error(4) < error(3) < error(2)


def test_sign_fix_makes_inner_products_unbiased():
    """Without step 4, inner products shrink systematically."""
    keys = random_keys(4000)
    store = TurboKeys(2)
    store.append(keys)

    def slope():
        # Inner product of each key with its compressed copy, relative to the true value.
        return ((store.restore() * keys).sum() / (keys * keys).sum()).item()

    corrected = slope()
    store.error_norms = torch.zeros_like(store.error_norms)  # turn off step 4
    assert corrected == pytest.approx(1, abs=0.02)
    assert slope() < 0.8


def test_zero_vector():
    store = TurboKeys(3)
    store.append(torch.zeros(1, 2, 4, 64))
    assert torch.equal(store.restore(), torch.zeros(1, 2, 4, 64))


@pytest.mark.parametrize("make", [turbo_cache, kivi_original_cache])
def test_layer_keeps_tokens_and_fp16_part(make):
    keys, values = random_keys(100), random_keys(100, seed=1)
    layer = make(4).layer_class_to_replicate()
    for start in range(0, 100, 10):
        out_keys, out_values = layer.update(
            keys[:, :, start : start + 10], values[:, :, start : start + 10]
        )
    assert layer.get_seq_length() == 100
    assert layer.old_keys.tokens == layer.old_values.tokens == 64
    assert torch.equal(out_keys[:, :, 64:], keys[:, :, 64:])
    assert torch.equal(out_values[:, :, 64:], values[:, :, 64:])
    assert (out_values - values).abs().max() < 0.3
    assert layer.old_values.stored.scale.numel() == 2 * 64 * 2  # heads x tokens x 2 chunks


def test_unsupported_bits_raises():
    with pytest.raises(ValueError):
        TurboKeys(8)


def test_without_sign_fix_all_bits_go_to_levels():
    keys = random_keys(50).half()
    store = TurboKeys(4, sign_fix=False)
    store.append(keys)
    assert store.nbytes == 2 * 50 * (64 * 4 // 8 + 2)  # only one FP16 norm left
    assert (store.restore() - keys).float().pow(2).mean() < 0.02


def test_outlier_split_keeps_channel_order_and_reduces_error():
    keys = random_keys(100)
    keys[:, 0, :, 5] += 100  # each head has its outlier in a different channel
    keys[:, 1, :, 40] += 100
    split, whole = SplitTurboKeys(4, outliers=8), TurboKeys(4)
    for piece in keys.split([60, 40], dim=2):
        split.append(piece)
        whole.append(piece)
    assert split.order[0, 0] == 5 and split.order[1, 0] == 40

    clean = [c for c in range(64) if c not in (5, 40)]

    def error(store):
        return (store.restore() - keys)[..., clean].pow(2).mean()

    assert error(split) < error(whole) / 3
