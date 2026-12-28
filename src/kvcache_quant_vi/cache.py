"""KV cache đã nén, dùng thay cho cache gốc của Transformers.

Token mới được giữ tạm ở FP16. Cứ dư ra đủ `group` token thì nén cả nhóm một lần
rồi không bao giờ nén lại, nên sai số không bị cộng dồn. Luôn chừa lại ít nhất
`recent` token mới nhất ở FP16 (nếu đã đọc đủ nhiều):

    [nhóm 1 đã nén][nhóm 2 đã nén] ... [vài token mới nhất còn FP16]
"""

from functools import lru_cache, partial

import torch
from torch import Tensor
from transformers.cache_utils import Cache, DynamicLayer

from kvcache_quant_vi.quant import QuantizedTensor, quantize

# Khi nén, dữ liệu có dạng [nhóm, batch, head, token, channel] (chiều 0 đến 4).
# Mỗi hằng số dưới đây liệt kê các chiều DÙNG CHUNG một thước.
ONE_RULER = (1, 2, 3, 4)  # cả nhóm chung một thước
PER_CHANNEL = (3,)  # các token chung thước, mỗi cột (channel) một thước riêng
PER_TOKEN = (4,)  # các cột chung thước, mỗi hàng (token) một thước riêng


@lru_cache
def random_rotation(channels: int, device: torch.device) -> Tensor:
    """Ma trận xoay ngẫu nhiên [channel, channel], cố định và dùng chung cho mọi layer.

    Ma trận này rất nhỏ (64 x 64 với Qwen2.5-0.5B) và không lớn theo context, nên
    không tính vào bộ nhớ cache.
    """
    rng = torch.Generator().manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(channels, channels, generator=rng))
    return q.to(device)


class CompressedGroups:
    """Các nhóm token đã nén của Key, hoặc của Value, trong một layer."""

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
        self.channel_group = channel_group  # cắt mỗi hàng thành các đoạn, mỗi đoạn một thước
        self.stored: QuantizedTensor | None = None

    def append(self, x: Tensor) -> None:
        """Nén x [batch, head, token, channel]; số token phải chia hết cho `group`."""
        if self.rotate:  # trộn các cột để outlier được dàn đều ra
            x = (x.float() @ random_rotation(x.shape[-1], x.device)).to(x.dtype)
        # [batch, head, token, channel] -> [nhóm, batch, head, token trong nhóm, channel]
        groups = torch.stack(x.split(self.group, dim=2))
        shared = self.shared
        if self.channel_group:  # [..., channel] -> [..., đoạn, channel trong đoạn]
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
        """Giải nén tất cả nhóm và ghép lại thành [batch, head, token, channel]."""
        groups = self.stored.dequantize()
        if self.channel_group:
            groups = groups.flatten(-2)
        x = torch.cat(groups.unbind(0), dim=2)
        if self.rotate:  # xoay ngược lại bằng ma trận chuyển vị
            x = (x.float() @ random_rotation(x.shape[-1], x.device).T).to(x.dtype)
        return x

    @property
    def tokens(self) -> int:
        return 0 if self.stored is None else self.stored.shape[0] * self.group

    @property
    def nbytes(self) -> int:
        return 0 if self.stored is None else self.stored.nbytes


class QuantizedLayer(DynamicLayer):
    """Cache nén của một layer. self.keys và self.values chỉ giữ phần còn FP16."""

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
            raise ValueError("group phải chia hết cho 4 để các nhóm nằm trọn trong byte")
        self.group = group
        self.recent = recent
        self.old_keys = CompressedGroups(bits, group, key_shared, rotate_keys)
        self.old_values = CompressedGroups(
            value_bits or bits, group, value_shared, rotate_values, value_group
        )

    def update(self, key_states: Tensor, value_states: Tensor, *args, **kwargs):
        # 1. Ghi token mới vào phần FP16, giống cache gốc.
        super().update(key_states, value_states)

        # 2. Chừa lại `recent` token mới nhất; phần còn lại đủ nhóm thì nén.
        full = (self.keys.shape[2] - self.recent) // self.group * self.group
        if full > 0:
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
    return Cache(layer_class_to_replicate=partial(QuantizedLayer, bits, group))


def kivi_cache(
    bits: int,
    group: int = 64,
    recent: int = 0,
    value_bits: int | None = None,
    rotate: str = "none",
) -> Cache:
    """Kiểu KIVI: Key mỗi cột một thước, Value mỗi hàng một thước.

    Outlier của Key nằm cố định ở vài cột, nên tách thước theo cột sẽ cô lập chúng.
    `value_bits` cho phép Value dùng số bit khác với Key.
    `rotate` là "none", "value" hoặc "both": xoay ngẫu nhiên trước khi nén, lấy ý
    tưởng từ TurboQuant (không phải bản cài đầy đủ của phương pháp đó).
    Paper: https://arxiv.org/abs/2402.02750
    """
    if rotate not in ("none", "value", "both"):
        raise ValueError(f"rotate không hợp lệ: {rotate}")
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
    """KIVI với thiết lập trong ví dụ context dài của tác giả: github.com/jy-yuan/KIVI

    Mỗi thước phủ 32 số (Key: 32 token của một cột, Value: 32 cột của một token), và
    giữ ít nhất 32 token mới nhất ở FP16.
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
