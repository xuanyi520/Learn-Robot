from jax import grad
import numpy as np
import torch

def f_np(a, b):
    return np.sin(a) * b ** 2 + a * b

a = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
b = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
(torch.sin(a) * b ** 2 + a * b).backward()
grad_auto = np.array([a.grad.item(), b.grad.item()])

h = 1e-6
#中心差分
grad_num = np.array([
    (f_np(0.7 + h, 1.3) - f_np(0.7 - h, 1.3)) / (2 * h),
    (f_np(0.7, 1.3 + h) - f_np(0.7, 1.3 - h)) / (2 * h),
])

print(f"自动求导 = {grad_auto}")
print(f"数值差分 = {grad_num}")
print(f"最大差   = {np.abs(grad_auto - grad_num).max():.2e}")