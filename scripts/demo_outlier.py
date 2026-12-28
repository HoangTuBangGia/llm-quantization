"""Xem một outlier làm hỏng kết quả nén thế nào."""

import torch

from kvcache_quant_vi import quantize, unpack


def show(values: list[float]) -> None:
    qx = quantize(torch.tensor(values), bits=2)
    print("x     =", values)
    print("scale =", round(qx.scale.item(), 3))
    print("q     =", unpack(qx.packed, qx.bits, qx.shape).tolist())
    print("x_hat =", [round(v, 3) for v in qx.dequantize().tolist()])
    print()


print("--- 2-bit, không có outlier ---")
show([-1.0, 0.2, 0.6, 2.0])
print("--- 2-bit, có outlier 20.0 ---")
show([-1.0, 0.2, 0.6, 20.0])

print("--- Tensor 1024 token x 64 channel (FP16), channel 0 lớn gấp 50 lần ---")
torch.manual_seed(0)
x = torch.randn(1024, 64)
x[:, 0] *= 50
x = x.half()
print(f"{'bit':>3}  {'dùng chung scale':<16}  {'sai số*':>8}  {'nhỏ hơn FP16':>12}")
for bits in (8, 4, 2):
    for name, dim in (("cả tensor", None), ("theo channel", 0), ("theo token", 1)):
        qx = quantize(x, bits, dim=dim)
        error = (qx.dequantize() - x)[:, 1:].float().abs().mean().item()
        print(f"{bits:>3}  {name:<16}  {error:>8.3f}  {x.nbytes / qx.nbytes:>11.2f}x")
print("* sai số trung bình của 63 channel bình thường")
