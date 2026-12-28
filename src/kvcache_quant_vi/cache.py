"""KV cache đã nén, dùng thay cho cache gốc của Transformers.

Token mới được giữ tạm ở FP16. Cứ đủ `group` token thì nén cả nhóm một lần rồi
không bao giờ nén lại, nên sai số không bị cộng dồn:

    [nhóm 1 đã nén][nhóm 2 đã nén] ... [vài token mới nhất còn FP16]
"""

from functools import partial

import torch
from torch import Tensor
from transformers.cache_utils import Cache, DynamicLayer

from kvcache_quant_vi.quant import QuantizedTensor, quantize


class CompressedGroups:
    """Các nhóm token đã nén của Key, hoặc của Value, trong một layer."""

    def __init__(self, bits: int, group: int):
        self.bits = bits
        self.group = group
        self.stored: QuantizedTensor | None = None

    def append(self, x: Tensor) -> None:
        """Nén x [batch, head, token, channel]; số token phải chia hết cho `group`."""
        # [batch, head, token, channel] -> [nhóm, batch, head, token trong nhóm, channel]
        groups = torch.stack(x.split(self.group, dim=2))
        new = quantize(groups, self.bits, dim=(1, 2, 3, 4))  # mỗi nhóm một thước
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
        """Giải nén tất cả nhóm và ghép lại thành [batch, head, token, channel]."""
        return torch.cat(self.stored.dequantize().unbind(0), dim=2)

    @property
    def tokens(self) -> int:
        return 0 if self.stored is None else self.stored.shape[0] * self.group

    @property
    def nbytes(self) -> int:
        return 0 if self.stored is None else self.stored.nbytes


class SimpleQuantizedLayer(DynamicLayer):
    """Cache nén của một layer. self.keys và self.values chỉ giữ phần còn FP16."""

    is_croppable = False

    def __init__(self, bits: int, group: int = 64):
        super().__init__()
        if group % 4:
            raise ValueError("group phải chia hết cho 4 để các nhóm nằm trọn trong byte")
        self.group = group
        self.old_keys = CompressedGroups(bits, group)
        self.old_values = CompressedGroups(bits, group)

    def update(self, key_states: Tensor, value_states: Tensor, *args, **kwargs):
        # 1. Ghi token mới vào phần FP16, giống cache gốc.
        super().update(key_states, value_states)

        # 2. Đủ nhóm thì nén, phần lẻ để lại chờ lần sau.
        full = self.keys.shape[2] // self.group * self.group
        if full:
            self.old_keys.append(self.keys[:, :, :full])
            self.old_values.append(self.values[:, :, :full])
            # clone để giải phóng thật phần FP16 đã nén, thay vì chỉ che nó đi
            self.keys = self.keys[:, :, full:].clone()
            self.values = self.values[:, :, full:].clone()

        # 3. Trả về toàn bộ cho model dùng: phần giải nén + phần FP16.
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
        """Số byte thật: phần đã nén, scale, offset và phần còn FP16."""
        compressed = self.old_keys.nbytes + self.old_values.nbytes
        return compressed + self.keys.nbytes + self.values.nbytes


def simple_cache(bits: int, group: int = 64) -> Cache:
    """Cache nén đơn giản: mỗi nhóm token dùng chung một thước cho mọi channel."""
    return Cache(layer_class_to_replicate=partial(SimpleQuantizedLayer, bits, group))
