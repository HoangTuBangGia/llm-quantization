"""Remove the constant part of the keys before compression, at no extra cache cost.

Some models (such as Qwen2.5) compute keys as K = W x + bias, then transform them by
token position (RoPE). `bias` is the same for every token and can be so large that it
drowns out W x, the informative part. Since `bias` is stored in the model and positions
are always known, the part to subtract can be recomputed instead of stored:

    RoPE(W x + bias) - RoPE(bias) = RoPE(W x)
"""

import torch
from torch import Tensor
from transformers.cache_utils import Cache


class KeyBias:
    """Constant part of the keys of one layer, computable at any position."""

    def __init__(self, bias: Tensor, rotary):
        self.bias = bias  # [head, channel]
        self.rotary = rotary

    def at(self, start: int, end: int) -> Tensor:
        """RoPE(bias) for tokens start to end - 1: [1, head, token, channel]."""
        positions = torch.arange(start, end, device=self.bias.device)[None]
        cos, sin = self.rotary(self.bias, positions)  # [1, token, channel]
        cos, sin = cos[:, None].float(), sin[:, None].float()
        bias = self.bias[None, :, None].float()
        first, second = bias.chunk(2, dim=-1)
        return bias * cos + torch.cat([-second, first], dim=-1) * sin


class BiasRemoved:
    """Wrap any key store: subtract the bias before storing, add it back when reading."""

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
    """Turn a compressed cache factory into one that also removes the key bias.

    Assumes the first token is at position 0, i.e. there is no left padding.
    """
    heads = model.config.num_key_value_heads
    biases = []
    for layer in model.model.layers:
        bias = layer.self_attn.k_proj.bias
        if bias is None:
            raise ValueError("This model has no key bias to remove")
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
