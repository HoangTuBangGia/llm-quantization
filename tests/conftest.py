import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


@pytest.fixture(scope="session")
def model():
    """Model tí hon với trọng số ngẫu nhiên, để test chạy nhanh trên CPU."""
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
    )
    return Qwen2ForCausalLM(config).eval()


@pytest.fixture(scope="session")
def ids():
    return torch.randint(0, 100, (1, 400), generator=torch.Generator().manual_seed(1))
