import pytest
import torch

from kvcache_quant_vi.cache import kivi_original_cache
from kvcache_quant_vi.turbo import SplitTurboKeys, TurboKeys, optimal_levels, turbo_cache

CPU = torch.device("cpu")


def random_keys(tokens, seed=0):
    return torch.randn(1, 2, tokens, 64, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_vach_doi_xung_va_day_o_gan_0(bits):
    levels, _ = optimal_levels(64, bits, CPU)
    assert len(levels) == 2**bits
    assert torch.allclose(levels, -levels.flip(0), atol=1e-4)
    gaps = levels.diff()
    if bits > 1:
        assert gaps[len(gaps) // 2] < gaps[0]


@pytest.mark.parametrize("bits", [2, 3, 4, 5])
def test_nen_tung_phan_giong_nen_mot_luot(bits):
    keys = random_keys(50)
    once, parts = TurboKeys(bits), TurboKeys(bits)
    once.append(keys)
    for piece in keys.split([1, 7, 42], dim=2):
        parts.append(piece)
    assert parts.tokens == 50
    assert torch.allclose(once.restore(), parts.restore(), atol=1e-5)


@pytest.mark.parametrize("bits", [2, 3, 4, 5])
def test_dung_so_bit_da_hua(bits):
    keys = random_keys(50).half()
    store = TurboKeys(bits)
    store.append(keys)
    # mỗi vector: 64 số x bits, cộng hai độ dài FP16
    assert store.nbytes == 2 * 50 * (64 * bits // 8 + 4)


def test_nhieu_bit_hon_thi_chinh_xac_hon():
    keys = random_keys(200)

    def error(bits):
        store = TurboKeys(bits)
        store.append(keys)
        return (store.restore() - keys).pow(2).mean().item()

    assert error(5) < error(4) < error(3) < error(2)


def test_buoc_sua_sai_lam_tich_vo_huong_khong_lech():
    """Không có bước 4, tích vô hướng bị co nhỏ lại một cách có hệ thống."""
    keys = random_keys(4000)
    store = TurboKeys(2)
    store.append(keys)

    def slope():
        # Tích vô hướng của mỗi Key với chính bản đã nén, so với giá trị đúng.
        return ((store.restore() * keys).sum() / (keys * keys).sum()).item()

    corrected = slope()
    store.error_norms = torch.zeros_like(store.error_norms)  # tắt bước 4
    assert corrected == pytest.approx(1, abs=0.02)
    assert slope() < 0.8


def test_vector_0_khong_loi():
    store = TurboKeys(3)
    store.append(torch.zeros(1, 2, 4, 64))
    assert torch.equal(store.restore(), torch.zeros(1, 2, 4, 64))


@pytest.mark.parametrize("make", [turbo_cache, kivi_original_cache])
def test_layer_giu_dung_token_va_phan_fp16(make):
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
    assert layer.old_values.stored.scale.numel() == 2 * 64 * 2  # head x token x 2 đoạn


def test_bao_loi_khi_so_bit_khong_ho_tro():
    with pytest.raises(ValueError):
        TurboKeys(8)


def test_tat_buoc_4_thi_dung_het_bit_cho_vach():
    keys = random_keys(50).half()
    store = TurboKeys(4, sign_fix=False)
    store.append(keys)
    assert store.nbytes == 2 * 50 * (64 * 4 // 8 + 2)  # chỉ còn một độ dài FP16
    assert (store.restore() - keys).float().pow(2).mean() < 0.02


def test_tach_outlier_giu_dung_thu_tu_cot_va_chinh_xac_hon():
    keys = random_keys(100)
    keys[:, 0, :, 5] += 100  # mỗi head có outlier ở một cột khác nhau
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
