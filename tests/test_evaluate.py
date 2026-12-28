import math

import pytest
import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from kvcache_quant_vi.evaluate import (
    cache_nbytes,
    memory_and_speed,
    needle_accuracy,
    perplexity,
    read_context,
)


@pytest.fixture(scope="module")
def model():
    """Model tí hon với trọng số ngẫu nhiên, để test chạy nhanh trên CPU."""
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
    )
    return Qwen2ForCausalLM(config).eval()


@pytest.fixture(scope="module")
def ids():
    return torch.randint(0, 100, (1, 400), generator=torch.Generator().manual_seed(1))


def test_perplexity_qua_cache_khop_voi_doc_mot_luot(model, ids):
    got = perplexity(model, ids, context=64, score=40, windows=1, step=7)
    with torch.inference_mode():
        logits = model(ids[:, :104]).logits[0, 63:103]
    loss = torch.nn.functional.cross_entropy(logits, ids[0, 64:104])
    assert got == pytest.approx(math.exp(loss.item()), rel=1e-4)


def test_pha_hong_cache_thi_perplexity_phai_doi(model, ids):
    """Nếu test này sai, phép đo không hề đọc cache và mọi kết quả nén đều vô nghĩa."""

    class BrokenCache(DynamicCache):
        def update(self, keys, values, *args, **kwargs):
            keys, values = super().update(keys, values, *args, **kwargs)
            return keys, torch.zeros_like(values)

    good = perplexity(model, ids, context=64, score=40, windows=1)
    broken = perplexity(model, ids, context=64, score=40, windows=1, make_cache=BrokenCache)
    assert abs(good - broken) > 1e-2


def test_bo_nho_cache_dung_cong_thuc(model, ids):
    cache = DynamicCache()
    with torch.inference_mode():
        read_context(model, ids[:, :50], cache)
    # K và V x layer x head x số chiều mỗi head x token x 4 byte (float32)
    assert cache_nbytes(cache) == 2 * 2 * 2 * 8 * 50 * 4


def test_do_toc_do_tra_ve_so_duong(model, ids):
    assert all(v > 0 for v in memory_and_speed(model, ids, 64, new_tokens=4).values())


def test_bao_loi_khi_van_ban_qua_ngan(model, ids):
    with pytest.raises(ValueError):
        perplexity(model, ids, context=4096)
    with pytest.raises(ValueError):
        needle_accuracy(model, None, ids, context=4096)
