"""Compressed KV cache, a replacement for the default Transformers cache.

New tokens are kept in FP16. Once `group` extra tokens have accumulated, the group is
compressed once and never again, so errors do not build up. At least the `recent`
newest tokens always stay in FP16 (once that many have been read):

    [compressed group 1][compressed group 2] ... [newest tokens, still FP16]
"""

from functools import lru_cache, partial

import torch
from torch import Tensor
from transformers.cache_utils import Cache, DynamicLayer

from kvcache_quant_vi.quant import QuantizedTensor, quantize

# Data is compressed in shape [group, batch, head, token, channel] (dims 0 to 4).
# Each constant lists the dimensions that SHARE one scale and offset.
ONE_RULER = (1, 2, 3, 4)  # one scale for the whole group
PER_CHANNEL = (3,)  # tokens share a scale: one scale per channel
PER_TOKEN = (4,)  # channels share a scale: one scale per token


@lru_cache
def random_rotation(channels: int, device: torch.device) -> Tensor:
    """Random rotation matrix [channel, channel], fixed and shared by all layers.

    It is tiny (64 x 64 for Qwen2.5-0.5B) and does not grow with the context, so it is
    not counted in the cache size.
    """
    rng = torch.Generator().manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(channels, channels, generator=rng))
    return q.to(device)


class CompressedGroups:
    """Compressed token groups for the keys, or the values, of one layer."""

    def __init__(
        self,
        bits: int,
        group: int,
        shared: tuple[int, ...],
        rotate: bool = False,
        channel_group: int | None = None,
    ):
        self.bits = bits
        self.group = group
        self.shared = shared
        self.rotate = rotate
        self.channel_group = channel_group  # split each row into chunks, one scale per chunk
        self.stored: QuantizedTensor | None = None

    def append(self, x: Tensor) -> None:
        """Compress x [batch, head, token, channel]; tokens must be a multiple of `group`."""
        if self.rotate:  # mix the channels so outliers are spread out
            x = (x.float() @ random_rotation(x.shape[-1], x.device)).to(x.dtype)
        # [batch, head, token, channel] -> [group, batch, head, token in group, channel]
        groups = torch.stack(x.split(self.group, dim=2))
        shared = self.shared
        if self.channel_group:  # [..., channel] -> [..., chunk, channel in chunk]
            groups = groups.unflatten(-1, (-1, self.channel_group))
            shared = (5,)
        new = quantize(groups, self.bits, dim=shared)
        if self.stored is None:
            self.stored = new
            return
        old = self.stored
        self.stored = QuantizedTensor(
            packed=torch.cat([old.packed, new.packed]),
            scale=torch.cat([old.scale, new.scale]),
            offset=torch.cat([old.offset, new.offset]),
            bits=self.bits,
            shape=torch.Size([old.shape[0] + new.shape[0], *new.shape[1:]]),
        )

    def restore(self) -> Tensor:
        """Decompress all groups into one tensor [batch, head, token, channel]."""
        groups = self.stored.dequantize()
        if self.channel_group:
            groups = groups.flatten(-2)
        x = torch.cat(groups.unbind(0), dim=2)
        if self.rotate:  # the transpose undoes the rotation
            x = (x.float() @ random_rotation(x.shape[-1], x.device).T).to(x.dtype)
        return x

    @property
    def tokens(self) -> int:
        return 0 if self.stored is None else self.stored.shape[0] * self.group

    @property
    def nbytes(self) -> int:
        return 0 if self.stored is None else self.stored.nbytes


class QuantizedLayer(DynamicLayer):
    """Compressed cache of one layer. self.keys and self.values hold only the FP16 part."""

    is_croppable = False

    def __init__(
        self,
        bits: int,
        group: int = 64,
        key_shared: tuple[int, ...] = ONE_RULER,
        value_shared: tuple[int, ...] = ONE_RULER,
        recent: int = 0,
        value_bits: int | None = None,
        rotate_keys: bool = False,
        rotate_values: bool = False,
        value_group: int | None = None,
    ):
        super().__init__()
        if group % 4:
            raise ValueError("group must be a multiple of 4 so that groups fill whole bytes")
        self.group = group
        self.recent = recent
        self.old_keys = CompressedGroups(bits, group, key_shared, rotate_keys)
        self.old_values = CompressedGroups(
            value_bits or bits, group, value_shared, rotate_values, value_group
        )

    def update(self, key_states: Tensor, value_states: Tensor, *args, **kwargs):
        # 1. Append the new tokens to the FP16 part, like the default cache.
        super().update(key_states, value_states)

        # 2. Keep the `recent` newest tokens; compress the rest in full groups.
        full = (self.keys.shape[2] - self.recent) // self.group * self.group
        if full > 0:
            self.old_keys.append(self.keys[:, :, :full])
            self.old_values.append(self.values[:, :, :full])
            # clone so the compressed FP16 memory is really freed, not just hidden
            self.keys = self.keys[:, :, full:].clone()
            self.values = self.values[:, :, full:].clone()

        # 3. Return everything to the model: decompressed part + FP16 part.
        if self.old_keys.stored is None:
            return self.keys, self.values
        return (
            torch.cat([self.old_keys.restore(), self.keys], dim=2),
            torch.cat([self.old_values.restore(), self.values], dim=2),
        )

    def get_seq_length(self) -> int:
        return self.old_keys.tokens + super().get_seq_length()

    @property
    def nbytes(self) -> int:
        """Actual size in bytes: compressed data, scales, offsets and the FP16 part."""
        compressed = self.old_keys.nbytes + self.old_values.nbytes
        return compressed + self.keys.nbytes + self.values.nbytes


def simple_cache(bits: int, group: int = 64) -> Cache:
    """Naive compressed cache: each token group shares one scale across all channels."""
    return Cache(layer_class_to_replicate=partial(QuantizedLayer, bits, group))


def kivi_cache(
    bits: int,
    group: int = 64,
    recent: int = 0,
    value_bits: int | None = None,
    rotate: str = "none",
) -> Cache:
    """KIVI-style cache: one scale per channel for keys, one per token for values.

    Key outliers stay in a few fixed channels, so per-channel scales isolate them.
    `value_bits` lets values use a different bit width than keys.
    `rotate` is "none", "value" or "both": apply a random rotation before compressing,
    an idea borrowed from TurboQuant (not a full implementation of that method).
    Paper: https://arxiv.org/abs/2402.02750
    """
    if rotate not in ("none", "value", "both"):
        raise ValueError(f"invalid rotate: {rotate}")
    layer = partial(
        QuantizedLayer,
        bits,
        group,
        key_shared=PER_CHANNEL,
        value_shared=PER_TOKEN,
        recent=recent,
        value_bits=value_bits,
        rotate_keys=rotate == "both",
        rotate_values=rotate != "none",
    )
    return Cache(layer_class_to_replicate=layer)


def kivi_original_cache(bits: int, value_bits: int | None = None) -> Cache:
    """KIVI with the settings of the authors' long-context example: github.com/jy-yuan/KIVI

    Each scale covers 32 numbers (keys: 32 tokens of a channel, values: 32 channels of a
    token), and at least the 32 newest tokens stay in FP16.
    """
    layer = partial(
        QuantizedLayer,
        bits,
        group=32,
        key_shared=PER_CHANNEL,
        value_shared=PER_TOKEN,
        recent=32,
        value_bits=value_bits,
        value_group=32,
    )
    return Cache(layer_class_to_replicate=layer)
