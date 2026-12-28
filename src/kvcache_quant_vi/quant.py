"""Basic quantization: map floats to 2/4/8-bit integers and back.

Both modes share one formula:

    q     = round((x - offset) / scale)      # integer from 0 to levels
    x_hat = q * scale + offset               # approximation of x

Asymmetric: offset = min, uses the full range [min, max].
Symmetric:  range [-absmax, absmax], zero is represented exactly.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

SUPPORTED_BITS = (2, 4, 8)
PACKABLE_BITS = (1, 2, 4, 8)  # widths that divide 8 pack evenly into bytes


def _check_bits(bits: int, allowed: tuple[int, ...]) -> None:
    if bits not in allowed:
        raise ValueError(f"bits must be one of {allowed}, got {bits}")


def pack(q: Tensor, bits: int) -> Tensor:
    """Pack small integers into bytes, e.g. four 2-bit values into one byte."""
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
    """Split bytes back into integers and drop the padding at the end."""
    _check_bits(bits, PACKABLE_BITS)
    mask = 2**bits - 1
    parts = [(packed >> (bits * i)) & mask for i in range(8 // bits)]
    return torch.stack(parts, dim=-1).reshape(-1)[: shape.numel()].view(shape)


@dataclass
class QuantizedTensor:
    """Compressed tensor: packed integers plus the scale and offset to restore them."""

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
        """Actual size in bytes, including scale and offset."""
        return self.packed.nbytes + self.scale.nbytes + self.offset.nbytes


def quantize(
    x: Tensor,
    bits: int,
    dim: int | tuple[int, ...] | None = None,
    symmetric: bool = False,
) -> QuantizedTensor:
    """Quantize x to `bits` bits.

    `dim` lists the dimensions that share one scale. For x of shape [token, channel]:
        dim=None -> one scale for the whole tensor
        dim=0    -> one scale per channel (KIVI keys)
        dim=1    -> one scale per token   (KIVI values)
    """
    _check_bits(bits, SUPPORTED_BITS)
    if dim is None:
        dim = tuple(range(x.ndim))

    xf = x.float()  # compute in float32 to avoid FP16 overflow
    if symmetric:
        high = xf.abs().amax(dim=dim, keepdim=True)
        low = -high
        levels = 2**bits - 2  # an even number of steps puts zero exactly in the middle
    else:
        low = xf.amin(dim=dim, keepdim=True)
        high = xf.amax(dim=dim, keepdim=True)
        levels = 2**bits - 1

    # scale and offset are stored in x's dtype, so cast them BEFORE computing q.
    scale = ((high - low) / levels).to(x.dtype)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    if symmetric:
        offset = (-(levels // 2) * scale.float()).to(x.dtype)
    else:
        offset = low.to(x.dtype)

    q = ((xf - offset.float()) / scale.float()).round().clamp(0, levels)
    return QuantizedTensor(pack(q, bits), scale, offset, bits, x.shape)
