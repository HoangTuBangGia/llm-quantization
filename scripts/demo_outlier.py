"""Show how a single outlier ruins quantization."""

import torch

from kvcache_quant_vi import quantize, unpack


def show(values: list[float]) -> None:
    qx = quantize(torch.tensor(values), bits=2)
    print("x     =", values)
    print("scale =", round(qx.scale.item(), 3))
    print("q     =", unpack(qx.packed, qx.bits, qx.shape).tolist())
    print("x_hat =", [round(v, 3) for v in qx.dequantize().tolist()])
    print()


print("--- 2-bit, no outlier ---")
show([-1.0, 0.2, 0.6, 2.0])
print("--- 2-bit, with outlier 20.0 ---")
show([-1.0, 0.2, 0.6, 20.0])

print("--- 1024 tokens x 64 channels (FP16), channel 0 is 50 times larger ---")
torch.manual_seed(0)
x = torch.randn(1024, 64)
x[:, 0] *= 50
x = x.half()
print(f"{'bits':>4}  {'one scale per':<13}  {'error*':>8}  {'vs FP16':>12}")
for bits in (8, 4, 2):
    for name, dim in (("tensor", None), ("channel", 0), ("token", 1)):
        qx = quantize(x, bits, dim=dim)
        error = (qx.dequantize() - x)[:, 1:].float().abs().mean().item()
        print(f"{bits:>4}  {name:<13}  {error:>8.3f}  {x.nbytes / qx.nbytes:>11.2f}x")
print("* mean error of the 63 normal channels")
