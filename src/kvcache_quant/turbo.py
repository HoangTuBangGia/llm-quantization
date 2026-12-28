"""TurboQuant compression, written from the paper https://arxiv.org/abs/2504.19874

Four steps for each key or value vector x with d numbers:

    1. Divide by the norm so that every vector has length 1.
    2. Apply a random rotation so the coordinates follow a known distribution.
    3. Round to the optimal levels for it (denser near 0), using bits - 1 bits.
    4. Use the last bit to store the sign of the error, which keeps inner products
       unbiased.

Step 4 is off by default, so that all `bits` go to step 3: it also makes the inner
products noisier, and the softmax in attention amplifies noise.

A few very large channels ruin steps 1 and 2 for all the others, so OutlierSplitStore
keeps them apart at 8 bits. The idea of 8-bit outlier channels comes from
https://github.com/scos-lab/turboquant

Unlike KIVI, the levels do not depend on the data, so no per-group scale is stored: only
the norm of each vector, and the norm of its error when step 4 is used.
"""

import math
from functools import lru_cache, partial

import torch
from torch import Tensor
from transformers.cache_utils import Cache

from kvcache_quant.cache import PER_CHANNEL, CompressedGroups, QuantizedLayer, random_rotation
from kvcache_quant.quant import pack, unpack

# How to split an integer into parts that pack evenly. 3-bit = 2-bit + 1-bit.
PLANES = {1: (1,), 2: (2,), 3: (2, 1), 4: (4,)}


@lru_cache
def optimal_levels(channels: int, bits: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Optimal levels (Lloyd-Max algorithm) and the borders between them.

    After the rotation, each coordinate of a unit vector has density proportional to
    (1 - t^2)^((d - 3) / 2). Find the 2^bits levels with the smallest squared error.
    """
    grid = torch.linspace(-1, 1, 20001, dtype=torch.float64)
    weight = (1 - grid**2).clamp(min=0) ** ((channels - 3) / 2)
    weight /= weight.sum()

    # Start from equal-probability levels, then repeat two steps until they settle.
    n = 2**bits
    middle = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    levels = grid[torch.searchsorted(weight.cumsum(0), middle)]
    for _ in range(500):
        borders = (levels[1:] + levels[:-1]) / 2  # borders lie halfway between two levels
        nearest = torch.bucketize(grid, borders)
        mass = torch.zeros(n, dtype=torch.float64).index_add(0, nearest, weight)
        total = torch.zeros(n, dtype=torch.float64).index_add(0, nearest, weight * grid)
        levels = total / mass  # move each level to the mean of its region
    borders = (levels[1:] + levels[:-1]) / 2
    return levels.float().to(device), borders.float().to(device)


@lru_cache
def random_sketch(channels: int, device: torch.device) -> Tensor:
    """Random matrix S used to store the signs of the error."""
    rng = torch.Generator().manual_seed(1)
    return torch.randn(channels, channels, generator=rng).to(device)


class TurboStore:
    """Compressed keys or values of one layer. Same interface as CompressedGroups."""

    def __init__(self, bits: int, sign_fix: bool = False):
        self.sign_fix = sign_fix
        self.level_bits = bits - 1 if sign_fix else bits  # step 4 takes one bit
        if self.level_bits not in PLANES:
            raise ValueError(f"{bits} bits is not supported with sign_fix={sign_fix}")
        self.planes: list[Tensor] = []  # level indices, packed
        self.signs: Tensor | None = None  # signs of the error, packed
        self.norms: Tensor | None = None  # norm of each vector [token, batch, head, 1]
        self.error_norms: Tensor | None = None
        self.channels = 0

    def append(self, x: Tensor) -> None:
        """Compress x [batch, head, token, channel]."""
        self.channels = d = x.shape[-1]
        # Put tokens first so that new data is always appended at the end.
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
        """Turn level indices into values, undo the rotation and restore the norm."""
        levels, _ = optimal_levels(self.channels, self.level_bits, index.device)
        return levels[index] @ random_rotation(self.channels, index.device).T * norms.float()

    def restore(self) -> Tensor:
        """Decompress into [batch, head, token, channel]."""
        d = self.channels
        shape = torch.Size([*self.norms.shape[:-1], d])
        index, shift = 0, 0
        for width, plane in zip(PLANES[self.level_bits], self.planes):
            index = index + (unpack(plane, width, shape).long() << shift)
            shift += width
        x = self._from_levels(index, self.norms)

        if self.sign_fix:
            signs = unpack(self.signs, 1, shape).float() * 2 - 1  # 0/1 to -1/+1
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


class OutlierSplitStore:
    """Store the `outliers` largest channels of each head at 8 bits, the rest with TurboQuant.

    Outlier channels are compressed like KIVI keys, with one scale per channel. They are
    chosen from the first `group` tokens and stay the same afterwards.
    """

    def __init__(self, bits: int, outliers: int, group: int, sign_fix: bool = False):
        if outliers <= 0 or outliers % 8:
            raise ValueError("outliers must be a positive multiple of 8 to fill whole bytes")
        self.outliers = outliers
        self.group = group
        self.big = CompressedGroups(8, group, PER_CHANNEL)
        self.rest = TurboStore(bits, sign_fix)
        self.order: Tensor | None = None  # channels from largest to smallest [head, channel]

    def append(self, x: Tensor) -> None:
        if self.order is None:
            energy = x[:, :, : self.group].float().pow(2).mean(dim=(0, 2))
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
    """Cache layer that compresses both keys and values with TurboQuant."""

    def __init__(
        self,
        bits: int,
        value_bits: int | None = None,
        outliers: int = 0,
        sign_fix: bool = False,
        group: int = 32,
        recent: int = 32,
    ):
        super().__init__(2, group, recent=recent)  # placeholder bits: both stores are replaced
        if outliers:
            self.old_keys = OutlierSplitStore(bits, outliers, group, sign_fix)
        else:
            self.old_keys = TurboStore(bits, sign_fix)
        self.old_values = TurboStore(value_bits or bits)


def turbo_cache(
    bits: int, value_bits: int | None = None, outliers: int = 0, sign_fix: bool = False
) -> Cache:
    """TurboQuant cache. `outliers` and `sign_fix` only affect the keys."""
    layer = partial(TurboLayer, bits, value_bits, outliers, sign_fix)
    return Cache(layer_class_to_replicate=layer)
