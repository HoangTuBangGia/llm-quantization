import copy

import pytest
import torch
from transformers import DynamicCache

from kvcache_quant.bias import KeyBias, remove_key_bias
from kvcache_quant.cache import kivi_original_cache
from kvcache_quant.evaluate import cache_nbytes, read_context
from kvcache_quant.turbo import turbo_cache


@pytest.fixture(scope="module")
def biased(model):
    """Copy of the tiny model with a very large bias in one key channel."""
    model = copy.deepcopy(model)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.k_proj.bias.normal_(generator=torch.Generator().manual_seed(0))
            layer.self_attn.k_proj.bias[3] = 200
    return model


@torch.inference_mode()
def test_key_bias_matches_cached_keys(biased, ids):
    """Without the W x part, cached keys must equal RoPE(bias)."""
    model = copy.deepcopy(biased)
    for layer in model.model.layers:
        layer.self_attn.k_proj.weight.zero_()
    cache = DynamicCache()
    read_context(model, ids[:, :60], cache, chunk=25)
    bias = KeyBias(model.model.layers[1].self_attn.k_proj.bias.view(2, -1), model.model.rotary_emb)
    assert torch.allclose(cache.layers[1].keys, bias.at(0, 60), atol=1e-3)
    assert torch.allclose(cache.layers[1].keys[:, :, 40:], bias.at(40, 60), atol=1e-3)


@pytest.mark.parametrize("make", [lambda: kivi_original_cache(4), lambda: turbo_cache(4)])
@torch.inference_mode()
def test_bias_removal_reduces_error_at_no_memory_cost(biased, ids, make):
    # The tiny model has head_dim 8, so values cannot be split into chunks of 32 channels
    def make_small():
        layer_class = make().layer_class_to_replicate
        cache = make()

        def new_layer():
            layer = layer_class()
            if hasattr(layer.old_values, "channel_group"):
                layer.old_values.channel_group = None
            return layer

        cache.layer_class_to_replicate = new_layer
        return cache

    full, plain, fixed = DynamicCache(), make_small(), remove_key_bias(make_small, biased)()
    for cache in (full, plain, fixed):
        read_context(biased, ids[:, :200], cache, chunk=70)

    def error(cache):
        got = cache.layers[0].old_keys.restore()
        return (got - full.layers[0].keys[:, :, : got.shape[2]]).pow(2).mean()

    assert error(fixed) < error(plain) / 3
    assert cache_nbytes(fixed) == cache_nbytes(plain)


def test_model_without_bias_raises(model):
    model = copy.deepcopy(model)
    model.model.layers[0].self_attn.k_proj.bias = None
    with pytest.raises(ValueError):
        remove_key_bias(lambda: turbo_cache(4), model)
