"""Nén Key theo TurboQuant, tự viết lại từ paper https://arxiv.org/abs/2504.19874

Bốn bước, với mỗi vector Key x có d số:

    1. Chia cho độ dài để mọi vector dài bằng 1.
    2. Xoay ngẫu nhiên để các số trong vector có phân bố biết trước.
    3. Làm tròn về các vạch tối ưu cho phân bố đó (dày ở gần 0), tốn bits - 1 bit.
    4. Dùng 1 bit còn lại ghi dấu của phần sai số, để tích vô hướng không bị lệch.

Khác với KIVI, các vạch không phụ thuộc dữ liệu nên không cần lưu thước theo nhóm,
chỉ lưu hai số cho mỗi vector: độ dài của nó và độ dài phần sai số.
"""

import math
from functools import lru_cache, partial

import torch
from torch import Tensor
from transformers.cache_utils import Cache

from kvcache_quant_vi.cache import PER_CHANNEL, PER_TOKEN, QuantizedLayer, random_rotation
from kvcache_quant_vi.quant import pack, unpack

# Cách cắt một số nguyên thành các phần vừa khít trong byte. 3-bit = 2-bit + 1-bit.
PLANES = {1: (1,), 2: (2,), 3: (2, 1), 4: (4,)}


@lru_cache
def optimal_levels(channels: int, bits: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Các vạch tối ưu (thuật toán Lloyd-Max) và ranh giới giữa chúng.

    Sau khi xoay, mỗi số của một vector dài 1 có phân bố tỉ lệ với
    (1 - t^2)^((d - 3) / 2). Ta tìm 2^bits vạch cho sai số bình phương nhỏ nhất.
    """
    grid = torch.linspace(-1, 1, 20001, dtype=torch.float64)
    weight = (1 - grid**2).clamp(min=0) ** ((channels - 3) / 2)
    weight /= weight.sum()

    # Bắt đầu từ các vạch chia đều xác suất, rồi lặp hai bước đến khi ổn định.
    n = 2**bits
    middle = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    levels = grid[torch.searchsorted(weight.cumsum(0), middle)]
    for _ in range(500):
        borders = (levels[1:] + levels[:-1]) / 2  # ranh giới nằm giữa hai vạch
        nearest = torch.bucketize(grid, borders)
        mass = torch.zeros(n, dtype=torch.float64).index_add(0, nearest, weight)
        total = torch.zeros(n, dtype=torch.float64).index_add(0, nearest, weight * grid)
        levels = total / mass  # dời vạch về trung bình của vùng nó phụ trách
    borders = (levels[1:] + levels[:-1]) / 2
    return levels.float().to(device), borders.float().to(device)


@lru_cache
def random_sketch(channels: int, device: torch.device) -> Tensor:
    """Ma trận ngẫu nhiên S dùng để ghi dấu phần sai số."""
    rng = torch.Generator().manual_seed(1)
    return torch.randn(channels, channels, generator=rng).to(device)


class TurboKeys:
    """Các Key đã nén của một layer. Có cùng cách dùng với CompressedGroups."""

    def __init__(self, bits: int):
        if bits - 1 not in PLANES:
            raise ValueError(f"TurboQuant hỗ trợ 2 đến 5 bit, nhận được {bits}")
        self.level_bits = bits - 1  # 1 bit còn lại dành cho dấu
        self.planes: list[Tensor] = []  # số thứ tự vạch, đã đóng gói
        self.signs: Tensor | None = None  # dấu của phần sai số, đã đóng gói
        self.norms: Tensor | None = None  # độ dài mỗi vector [token, batch, head, 1]
        self.error_norms: Tensor | None = None
        self.channels = 0

    def append(self, x: Tensor) -> None:
        """Nén x [batch, head, token, channel]."""
        self.channels = d = x.shape[-1]
        # Đưa token lên đầu để dữ liệu mới luôn nối vào cuối.
        vectors = x.movedim(2, 0).float()
        norms = vectors.norm(dim=-1, keepdim=True).to(x.dtype)
        safe_norms = norms.float().clamp(min=1e-6)

        rotated = vectors / safe_norms @ random_rotation(d, x.device)
        _, borders = optimal_levels(d, self.level_bits, x.device)
        index = torch.bucketize(rotated, borders)

        error = vectors - self._from_levels(index, norms)
        signs = error @ random_sketch(d, x.device).T > 0
        error_norms = error.norm(dim=-1, keepdim=True).to(x.dtype)

        planes, shift = [], 0
        for width in PLANES[self.level_bits]:
            planes.append(pack((index >> shift) & (2**width - 1), width))
            shift += width
        signs = pack(signs, 1)

        if self.norms is None:
            self.planes, self.signs = planes, signs
            self.norms, self.error_norms = norms, error_norms
        else:
            self.planes = [torch.cat(pair) for pair in zip(self.planes, planes)]
            self.signs = torch.cat([self.signs, signs])
            self.norms = torch.cat([self.norms, norms])
            self.error_norms = torch.cat([self.error_norms, error_norms])

    def _from_levels(self, index: Tensor, norms: Tensor) -> Tensor:
        """Đổi số thứ tự vạch thành giá trị, xoay ngược và trả lại độ dài cũ."""
        levels, _ = optimal_levels(self.channels, self.level_bits, index.device)
        return levels[index] @ random_rotation(self.channels, index.device).T * norms.float()

    def restore(self) -> Tensor:
        """Giải nén thành [batch, head, token, channel]."""
        d = self.channels
        shape = torch.Size([*self.norms.shape[:-1], d])
        index, shift = 0, 0
        for width, plane in zip(PLANES[self.level_bits], self.planes):
            index = index + (unpack(plane, width, shape).long() << shift)
            shift += width
        signs = unpack(self.signs, 1, shape).float() * 2 - 1  # 0/1 thành -1/+1

        correction = signs @ random_sketch(d, signs.device)
        correction *= math.sqrt(math.pi / 2) / d * self.error_norms.float()
        x = self._from_levels(index, self.norms) + correction
        return x.movedim(0, 2).to(self.norms.dtype)

    @property
    def stored(self) -> Tensor | None:
        return self.norms

    @property
    def tokens(self) -> int:
        return 0 if self.norms is None else self.norms.shape[0]

    @property
    def nbytes(self) -> int:
        if self.norms is None:
            return 0
        parts = [*self.planes, self.signs, self.norms, self.error_norms]
        return sum(part.nbytes for part in parts)


class TurboLayer(QuantizedLayer):
    """Key nén kiểu TurboQuant; Value nén y hệt KIVI gốc để so sánh công bằng."""

    def __init__(self, bits: int, value_bits: int | None = None, group: int = 32, recent: int = 32):
        super().__init__(
            2,  # chỉ là giá trị tạm: phần Key được thay ngay bên dưới
            group,
            key_shared=PER_CHANNEL,
            value_shared=PER_TOKEN,
            recent=recent,
            value_bits=value_bits or bits,
            value_group=32,
        )
        self.old_keys = TurboKeys(bits)


def turbo_cache(
    bits: int, value_bits: int | None = None, group: int = 32, recent: int = 32
) -> Cache:
    """Cache với Key nén kiểu TurboQuant và Value nén kiểu KIVI gốc."""
    return Cache(layer_class_to_replicate=partial(TurboLayer, bits, value_bits, group, recent))
