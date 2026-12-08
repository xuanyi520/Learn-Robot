"""N1 张量与自动求导：三个实验，按顺序跑。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python N1_1.py
"""

import numpy as np
import torch

torch.set_printoptions(precision=6)


# ════════════ 实验 1：张量是什么 ════════════
print("=" * 60)
print("实验 1：张量 = 有形状、有类型、有设备的数组")

x = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
print("x =")
print(x)
print(f"shape = {tuple(x.shape)}   dtype = {x.dtype}   device = {x.device}")

# 形状决定矩阵乘法能不能做：(2,3) @ (3,4) -> (2,4)
w = torch.zeros(3, 4)
print(f"x.shape={tuple(x.shape)}  w.shape={tuple(w.shape)}  "
      f"-> (x @ w).shape={tuple((x @ w).shape)}")

# 和 numpy 共享同一块内存：改 numpy，torch 跟着变
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)
arr[0] = 99.0
print(f"改 numpy 后 torch 看到：{t}   （共享内存，不是复制）")


# ════════════ 实验 2：自动求导就是链式法则 ════════════
print("=" * 60)
print("实验 2：z = (2x+1)^2，在 x=3 处的导数")

x = torch.tensor(3.0, requires_grad=True)
u = 2 * x + 1          # u = 7
z = u ** 2             # z = 49
z.backward()           # 从 z 往回推，每步乘局部导数
print(f"u = {u.item():.1f}   z = {z.item():.1f}")
print(f"x.grad = {x.grad.item():.1f}   手推：dz/dx = 2u * 2 = {2 * u.item() * 2:.1f}")

# 多变量：两个输入，各自求偏导
print("\n多变量：f = a*b + a^2，在 a=2, b=5")
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(5.0, requires_grad=True)
f = a * b + a ** 2
f.backward()
print(f"df/da = {a.grad.item():.1f}   手推：b + 2a = {5.0 + 2 * 2.0:.1f}")
print(f"df/db = {b.grad.item():.1f}   手推：a     = {2.0:.1f}")


# ════════════ 实验 3：梯度检验，和数值差分对账 ════════════
print("=" * 60)
print("实验 3：自动求导 vs 数值差分（就是 A3 里那个数值雅可比）")


def f(a, b):
    """一个两个输入的函数，用来对账。"""
    return torch.sin(a) * b ** 2 + a * b


def f_np(a, b):
    """同样的函数，numpy 版，给差分用。"""
    return np.sin(a) * b ** 2 + a * b


# 自动求导
a = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
b = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
f(a, b).backward()
grad_auto = np.array([a.grad.item(), b.grad.item()])

# 数值差分：中心差分，步长 h
h = 1e-6
p0 = f_np(0.7, 1.3)
grad_num = np.array([
    (f_np(0.7 + h, 1.3) - f_np(0.7 - h, 1.3)) / (2 * h),
    (f_np(0.7, 1.3 + h) - f_np(0.7, 1.3 - h)) / (2 * h),
])

print(f"自动求导 = {grad_auto}")
print(f"数值差分 = {grad_num}")
print(f"最大差   = {np.abs(grad_auto - grad_num).max():.2e}")

# 手算对照
ca, cb = np.cos(0.7), 1.3
print(f"手推 df/da = cos(a)*b^2 + b = {ca * cb ** 2 + cb:.6f}")
print(f"手推 df/db = 2*sin(a)*b + a = {2 * np.sin(0.7) * cb + 0.7:.6f}")


# ════════════ 实验 4：三个必踩的坑 ════════════
print("=" * 60)
print("实验 4：三个坑，看它们分别怎么表现")

# 坑 1：张量默认不带梯度
y = torch.tensor(2.0)
print(f"普通张量 requires_grad = {y.requires_grad}（默认 False）")

# 坑 2：detach 会切断梯度
x = torch.tensor(3.0, requires_grad=True)
z1 = x ** 2
z2 = (x ** 2).detach()
print(f"z1.requires_grad = {z1.requires_grad}   z2.requires_grad = {z2.requires_grad}")

# 坑 3：梯度和它是累加的，不清零就会叠
w = torch.tensor(1.0, requires_grad=True)
for i in range(3):
    loss = (w ** 2)
    loss.backward()
    print(f"第 {i + 1} 次 backward 后 w.grad = {w.grad.item():.1f}")