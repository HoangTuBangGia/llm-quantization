"""Trừ phần cố định của Key trước khi nén, không tốn thêm bộ nhớ cache.

Một số model (như Qwen2.5) tính Key bằng K = W x + bias, rồi biến đổi theo vị trí
của token (RoPE). `bias` giống nhau với mọi token và có thể rất lớn, làm lu mờ phần
W x mang thông tin. Vì `bias` nằm sẵn trong model và vị trí token luôn biết trước,
ta tính lại được chính xác phần cần trừ thay vì phải lưu nó:

    RoPE(W x + bias) - RoPE(bias) = RoPE(W x)
"""

import torch
from torch import Tensor
from transformers.cache_utils import Cache


class KeyBias:
    """Phần cố định trong Key của một layer, tính được cho mọi vị trí."""

    def __init__(self, bias: Tensor, rotary):
        self.bias = bias  # [head, channel]
        self.rotary = rotary

    def at(self, start: int, end: int) -> Tensor:
        """RoPE(bias) cho các token từ start đến end - 1: [1, head, token, channel]."""
        positions = torch.arange(start, end, device=self.bias.device)[None]
        cos, sin = self.rotary(self.bias, positions)  # [1, token, channel]
        cos, sin = cos[:, None].float(), sin[:, None].float()
        bias = self.bias[None, :, None].float()
        first, second = bias.chunk(2, dim=-1)
        return bias * cos + torch.cat([-second, first], dim=-1) * sin


class BiasRemoved:
    """Bọc ngoài một kho Key bất kỳ: trừ bias trước khi cất, cộng lại khi lấy ra."""

    def __init__(self, store, bias: KeyBias):
        self.store = store
        self.bias = bias

    def append(self, x: Tensor) -> None:
        start = self.store.tokens
        fixed = self.bias.at(start, start + x.shape[2])
        self.store.append((x.float() - fixed).to(x.dtype))

    def restore(self) -> Tensor:
        x = self.store.restore()
        return (x.float() + self.bias.at(0, self.store.tokens)).to(x.dtype)

    @property
    def stored(self):
        return self.store.stored

    @property
    def tokens(self) -> int:
        return self.store.tokens

    @property
    def nbytes(self) -> int:
        return self.store.nbytes


def remove_key_bias(make_cache, model):
    """Biến một hàm tạo cache nén thành hàm tạo cache nén có trừ bias.

    Giả định token đầu tiên ở vị trí 0, tức là câu không có phần đệm ở bên trái.
    """
    heads = model.config.num_key_value_heads
    biases = []
    for layer in model.model.layers:
        bias = layer.self_attn.k_proj.bias
        if bias is None:
            raise ValueError("Model này không có bias trong Key, không có gì để trừ")
        biases.append(KeyBias(bias.detach().view(heads, -1), model.model.rotary_emb))

    def make() -> Cache:
        new_layer = make_cache().layer_class_to_replicate
        layers = []
        for bias in biases:
            layer = new_layer()
            layer.old_keys = BiasRemoved(layer.old_keys, bias)
            layers.append(layer)
        return Cache(layers=layers)

    return make
