import pytest
import torch

from kvcache_quant_vi import pack, quantize, unpack


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("n", [1, 3, 4, 17])
def test_pack_roi_unpack_khop_tung_so(bits, n):
    q = torch.randint(0, 2**bits, (2, n), dtype=torch.uint8)
    assert torch.equal(unpack(pack(q, bits), bits, q.shape), q)


def test_2bit_ghep_4_so_vao_1_byte():
    assert pack(torch.tensor([1, 3, 0, 2]), 2).numel() == 1


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("dim", [None, 0, 1])
def test_sai_so_khong_qua_nua_scale(bits, symmetric, dim):
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(0))
    qx = quantize(x, bits, dim=dim, symmetric=symmetric)
    assert ((qx.dequantize() - x).abs() <= qx.scale / 2 + 1e-5).all()


def test_doi_xung_giu_dung_so_0():
    x = torch.tensor([-1.0, 0.0, 3.0])
    assert quantize(x, 4, symmetric=True).dequantize()[1] == 0


@pytest.mark.parametrize("symmetric", [False, True])
def test_tensor_hang_so_khong_chia_cho_0(symmetric):
    x = torch.zeros(8)
    assert torch.equal(quantize(x, 2, symmetric=symmetric).dequantize(), x)


def test_scale_theo_channel_chan_duoc_outlier():
    x = torch.randn(256, 16, generator=torch.Generator().manual_seed(0))
    x[:, 3] *= 100  # một channel có giá trị rất lớn
    others = [c for c in range(16) if c != 3]

    def error(dim):
        return (quantize(x, 4, dim=dim).dequantize() - x)[:, others].abs().mean()

    assert error(0) < error(None) / 5


def test_fp16_giu_kieu_va_giam_bo_nho():
    x = torch.randn(1024, 64).half()
    qx = quantize(x, 2, dim=0)
    assert qx.dequantize().dtype == torch.float16
    assert x.nbytes / 8 < qx.nbytes < x.nbytes / 7


def test_bao_loi_khi_so_bit_khong_ho_tro():
    with pytest.raises(ValueError):
        quantize(torch.randn(4), 3)
