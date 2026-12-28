import pytest
import torch

from kvcache_quant_vi import pack, quantize, unpack


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("n", [1, 3, 4, 17])
def test_pack_unpack_round_trip(bits, n):
    q = torch.randint(0, 2**bits, (2, n), dtype=torch.uint8)
    assert torch.equal(unpack(pack(q, bits), bits, q.shape), q)


def test_four_2bit_values_fit_in_one_byte():
    assert pack(torch.tensor([1, 3, 0, 2]), 2).numel() == 1


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("dim", [None, 0, 1])
def test_error_is_at_most_half_a_scale(bits, symmetric, dim):
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(0))
    qx = quantize(x, bits, dim=dim, symmetric=symmetric)
    assert ((qx.dequantize() - x).abs() <= qx.scale / 2 + 1e-5).all()


def test_symmetric_keeps_zero_exact():
    x = torch.tensor([-1.0, 0.0, 3.0])
    assert quantize(x, 4, symmetric=True).dequantize()[1] == 0


@pytest.mark.parametrize("symmetric", [False, True])
def test_constant_tensor_does_not_divide_by_zero(symmetric):
    x = torch.zeros(8)
    assert torch.equal(quantize(x, 2, symmetric=symmetric).dequantize(), x)


def test_per_channel_scale_isolates_outlier():
    x = torch.randn(256, 16, generator=torch.Generator().manual_seed(0))
    x[:, 3] *= 100  # one channel has very large values
    others = [c for c in range(16) if c != 3]

    def error(dim):
        return (quantize(x, 4, dim=dim).dequantize() - x)[:, others].abs().mean()

    assert error(0) < error(None) / 5


def test_fp16_keeps_dtype_and_saves_memory():
    x = torch.randn(1024, 64).half()
    qx = quantize(x, 2, dim=0)
    assert qx.dequantize().dtype == torch.float16
    assert x.nbytes / 8 < qx.nbytes < x.nbytes / 7


def test_unsupported_bits_raises():
    with pytest.raises(ValueError):
        quantize(torch.randn(4), 3)
