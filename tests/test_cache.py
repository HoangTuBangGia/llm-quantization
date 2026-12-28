import pytest
import torch
from transformers import DynamicCache

from kvcache_quant_vi.cache import SimpleQuantizedLayer, simple_cache
from kvcache_quant_vi.evaluate import cache_nbytes, perplexity, read_context


def random_kv(tokens):
    g = torch.Generator().manual_seed(0)
    return torch.randn(1, 2, tokens, 8, generator=g), torch.randn(1, 2, tokens, 8, generator=g)


def test_giu_dung_thu_tu_va_so_token():
    keys, values = random_kv(150)
    layer = SimpleQuantizedLayer(bits=8, group=64)
    out_keys, out_values = layer.update(keys, values)
    assert layer.get_seq_length() == 150
    assert layer.old_keys.tokens == 128
    assert torch.allclose(out_keys, keys, atol=0.03)
    assert torch.allclose(out_values, values, atol=0.03)
    assert torch.equal(out_keys[:, :, 128:], keys[:, :, 128:])  # phần mới còn nguyên


def test_doc_mot_luot_hay_tung_token_deu_luu_giong_nhau():
    keys, values = random_kv(70)
    once = SimpleQuantizedLayer(bits=2, group=16)
    once_out = once.update(keys, values)
    slow = SimpleQuantizedLayer(bits=2, group=16)
    for t in range(70):
        slow_out = slow.update(keys[:, :, t : t + 1], values[:, :, t : t + 1])
    assert torch.equal(once_out[0], slow_out[0])
    assert torch.equal(once_out[1], slow_out[1])


def test_chua_du_nhom_thi_giong_het_ban_goc(model, ids):
    with torch.inference_mode():
        a = read_context(model, ids[:, :50], DynamicCache())
        b = read_context(model, ids[:, :50], simple_cache(2, group=64))
    assert torch.equal(a, b)


def test_cang_nhieu_bit_cang_gan_ban_goc(model, ids):
    base = perplexity(model, ids, context=256, score=40, windows=1)

    def gap(bits):
        return abs(
            perplexity(model, ids, 256, score=40, windows=1, make_cache=lambda: simple_cache(bits))
            - base
        )

    assert gap(8) < gap(2)
    assert gap(8) < 0.01 * base


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_bo_nho_giam_that(model, ids, bits):
    full, small = DynamicCache(), simple_cache(bits)
    with torch.inference_mode():
        read_context(model, ids[:, :256], full)
        read_context(model, ids[:, :256], small)
    # Model test dùng float32, nên lý thuyết là 32 / bits lần.
    assert 0.9 * 32 / bits < cache_nbytes(full) / cache_nbytes(small) <= 32 / bits
