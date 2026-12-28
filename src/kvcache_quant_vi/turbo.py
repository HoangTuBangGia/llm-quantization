"""Nén Key theo TurboQuant, tự viết lại từ paper https://arxiv.org/abs/2504.19874

Bốn bước, với mỗi vector Key x có d số:

    1. Chia cho độ dài để mọi vector dài bằng 1.
    2. Xoay ngẫu nhiên để các số trong vector có phân bố biết trước.
    3. Làm tròn về các vạch tối ưu cho phân bố đó (dày ở gần 0), tốn bits - 1 bit.
    4. Dùng 1 bit còn lại ghi dấu của phần sai số, để tích vô hướng không bị lệch.
       Có thể tắt bước này và dành cả `bits` cho bước 3.

Khi thí nghiệm trên LLM, paper còn tách riêng các cột outlier (SplitTurboKeys).

Khác với KIVI, các vạch không phụ thuộc dữ liệu nên không cần lưu thước theo nhóm,
chỉ lưu độ dài của mỗi vector, và độ dài phần sai số nếu có bước 4.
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

    def __init__(self, bits: int, sign_fix: bool = True):
        self.sign_fix = sign_fix
        self.level_bits = bits - 1 if sign_fix else bits  # bước 4 dùng mất 1 bit
        if self.level_bits not in PLANES:
            raise ValueError(f"Không hỗ trợ {bits} bit với sign_fix={sign_fix}")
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

        planes, shift = [], 0
        for width in PLANES[self.level_bits]:
            planes.append(pack((index >> shift) & (2**width - 1), width))
            shift += width
        first = self.norms is None
        self.planes = planes if first else [torch.cat(p) for p in zip(self.planes, planes)]
        self.norms = norms if first else torch.cat([self.norms, norms])

        if self.sign_fix:
            error = vectors - self._from_levels(index, norms)
            signs = pack(error @ random_sketch(d, x.device).T > 0, 1)
            error_norms = error.norm(dim=-1, keepdim=True).to(x.dtype)
            self.signs = signs if first else torch.cat([self.signs, signs])
            self.error_norms = error_norms if first else torch.cat([self.error_norms, error_norms])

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
        x = self._from_levels(index, self.norms)

        if self.sign_fix:
            signs = unpack(self.signs, 1, shape).float() * 2 - 1  # 0/1 thành -1/+1
            correction = signs @ random_sketch(d, signs.device)
            x = x + correction * math.sqrt(math.pi / 2) / d * self.error_norms.float()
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
        parts = [*self.planes, self.norms]
        if self.sign_fix:
            parts += [self.signs, self.error_norms]
        return sum(part.nbytes for part in parts)


class SplitTurboKeys:
    """Tách `outliers` cột lớn nhất của mỗi head ra nén riêng, với thêm 1 bit.

    Hai phần được xoay riêng nên outlier không lây sang các cột còn lại. Paper không
    nói rõ cách chọn cột (theo những gì ta đọc được); ở đây ta chọn các cột có giá trị
    lớn nhất trong nhóm token đầu tiên, rồi giữ nguyên lựa chọn đó.
    """

    def __init__(self, bits: int, outliers: int, sign_fix: bool = True):
        if outliers <= 0 or outliers % 8:
            raise ValueError("số cột outlier phải là bội số dương của 8 để vừa khít trong byte")
        self.outliers = outliers
        self.big = TurboKeys(bits + 1, sign_fix)
        self.rest = TurboKeys(bits, sign_fix)
        self.order: Tensor | None = None  # thứ tự cột từ lớn đến nhỏ [head, channel]

    def append(self, x: Tensor) -> None:
        if self.order is None:
            energy = x.float().pow(2).mean(dim=(0, 2))
            self.order = energy.argsort(dim=-1, descending=True).to(torch.uint8)
        x = x.gather(-1, self._expand(self.order.long(), x))
        self.big.append(x[..., : self.outliers])
        self.rest.append(x[..., self.outliers :])

    def restore(self) -> Tensor:
        x = torch.cat([self.big.restore(), self.rest.restore()], dim=-1)
        original_order = self.order.long().argsort(dim=-1)
        return x.gather(-1, self._expand(original_order, x))

    @staticmethod
    def _expand(order: Tensor, x: Tensor) -> Tensor:
        return order[None, :, None].expand_as(x)

    @property
    def stored(self) -> Tensor | None:
        return self.order

    @property
    def tokens(self) -> int:
        return self.rest.tokens

    @property
    def nbytes(self) -> int:
        order = 0 if self.order is None else self.order.nbytes
        return self.big.nbytes + self.rest.nbytes + order


class TurboLayer(QuantizedLayer):
    """Key nén kiểu TurboQuant; Value nén y hệt KIVI gốc để so sánh công bằng."""

    def __init__(
        self,
        bits: int,
        value_bits: int | None = None,
        outliers: int = 0,
        sign_fix: bool = True,
        group: int = 32,
        recent: int = 32,
    ):
        super().__init__(
            2,  # chỉ là giá trị tạm: phần Key được thay ngay bên dưới
            group,
            key_shared=PER_CHANNEL,
            value_shared=PER_TOKEN,
            recent=recent,
            value_bits=value_bits or bits,
            value_group=32,
        )
        if outliers:
            self.old_keys = SplitTurboKeys(bits, outliers, sign_fix)
        else:
            self.old_keys = TurboKeys(bits, sign_fix)


def turbo_cache(
    bits: int, value_bits: int | None = None, outliers: int = 0, sign_fix: bool = True
) -> Cache:
    """Cache với Key nén kiểu TurboQuant và Value nén kiểu KIVI gốc."""
    layer = partial(TurboLayer, bits, value_bits, outliers, sign_fix)
    return Cache(layer_class_to_replicate=layer)
