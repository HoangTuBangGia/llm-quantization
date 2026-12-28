"""Quantize cơ bản: đổi số thực thành số nguyên 2/4/8-bit và ngược lại.

Công thức dùng chung cho cả hai kiểu:

    q     = round((x - offset) / scale)      # số nguyên từ 0 đến levels
    x_hat = q * scale + offset               # giá trị gần đúng của x

Bất đối xứng: offset = min, dùng hết khoảng [min, max].
Đối xứng:     khoảng [-absmax, absmax], số 0 luôn được giữ chính xác.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

SUPPORTED_BITS = (2, 4, 8)
PACKABLE_BITS = (1, 2, 4, 8)  # số nguyên chia hết 8 thì ghép vừa khít trong byte


def _check_bits(bits: int, allowed: tuple[int, ...]) -> None:
    if bits not in allowed:
        raise ValueError(f"bits phải thuộc {allowed}, nhận được {bits}")


def pack(q: Tensor, bits: int) -> Tensor:
    """Ghép các số nguyên nhỏ vào từng byte. Ví dụ 2-bit: 4 số thành 1 byte."""
    _check_bits(bits, PACKABLE_BITS)
    per_byte = 8 // bits
    flat = q.reshape(-1).to(torch.uint8)
    padding = -flat.numel() % per_byte
    flat = torch.nn.functional.pad(flat, (0, padding)).view(-1, per_byte)

    packed = torch.zeros(flat.shape[0], dtype=torch.uint8, device=q.device)
    for i in range(per_byte):
        packed |= flat[:, i] << (bits * i)
    return packed


def unpack(packed: Tensor, bits: int, shape: torch.Size) -> Tensor:
    """Tách các byte trở lại thành số nguyên, bỏ phần đệm ở cuối."""
    _check_bits(bits, PACKABLE_BITS)
    mask = 2**bits - 1
    parts = [(packed >> (bits * i)) & mask for i in range(8 // bits)]
    return torch.stack(parts, dim=-1).reshape(-1)[: shape.numel()].view(shape)


@dataclass
class QuantizedTensor:
    """Tensor đã nén: số nguyên đóng gói, cộng scale và offset để giải nén."""

    packed: Tensor
    scale: Tensor
    offset: Tensor
    bits: int
    shape: torch.Size

    def dequantize(self) -> Tensor:
        q = unpack(self.packed, self.bits, self.shape)
        x_hat = q.float() * self.scale.float() + self.offset.float()
        return x_hat.to(self.scale.dtype)

    @property
    def nbytes(self) -> int:
        """Số byte thật, tính cả scale và offset."""
        return self.packed.nbytes + self.scale.nbytes + self.offset.nbytes


def quantize(
    x: Tensor,
    bits: int,
    dim: int | tuple[int, ...] | None = None,
    symmetric: bool = False,
) -> QuantizedTensor:
    """Nén x xuống `bits` bit.

    `dim` là các chiều dùng chung một scale. Với x có shape [token, channel]:
        dim=None -> cả tensor chung một scale
        dim=0    -> mỗi channel một scale (KIVI dùng cho key)
        dim=1    -> mỗi token một scale   (KIVI dùng cho value)
    """
    _check_bits(bits, SUPPORTED_BITS)
    if dim is None:
        dim = tuple(range(x.ndim))

    xf = x.float()  # tính ở float32 để tránh tràn số của FP16
    if symmetric:
        high = xf.abs().amax(dim=dim, keepdim=True)
        low = -high
        levels = 2**bits - 2  # số mức chẵn thì số 0 mới nằm đúng giữa
    else:
        low = xf.amin(dim=dim, keepdim=True)
        high = xf.amax(dim=dim, keepdim=True)
        levels = 2**bits - 1

    # Lưu scale và offset cùng kiểu với x, nên phải ép kiểu TRƯỚC khi tính q.
    scale = ((high - low) / levels).to(x.dtype)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    if symmetric:
        offset = (-(levels // 2) * scale.float()).to(x.dtype)
    else:
        offset = low.to(x.dtype)

    q = ((xf - offset.float()) / scale.float()).round().clamp(0, levels)
    return QuantizedTensor(pack(q, bits), scale, offset, bits, x.shape)
