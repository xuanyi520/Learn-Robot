"""N4 优化器与学习率：三个实验。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python N4_1.py
"""

import math
import numpy as np
import torch
import torch.nn as nn

rng = np.random.default_rng(0)


# ════════════ 实验 1：同一份数据、同一个网络 ════════════
print("=" * 62)
print("实验 1：造数据与网络")

n = 400
x_np = rng.uniform(-2, 2, (n, 1))
y_np = np.sin(2 * x_np) + 0.5 * x_np + rng.normal(0, 0.1, x_np.shape)
X = torch.tensor(x_np, dtype=torch.float32)
Y = torch.tensor(y_np, dtype=torch.float32)


def build():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(1, 32), nn.Tanh(),
                         nn.Linear(32, 32), nn.Tanh(),
                         nn.Linear(32, 1))


model = build()
print(f"参数量 = {sum(p.numel() for p in model.parameters())}")


# ════════════ 实验 2：四种优化器比一比 ════════════
print("=" * 62)
print("实验 2：到达 loss < 0.01 需要多少步")


def train(make_opt, steps=3000, scheduler=None):
    model = build()
    opt = make_opt(model.parameters())
    if scheduler is not None:
        sched = scheduler(opt)
    first_hit = None
    for i in range(steps):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X), Y)
        loss.backward()
        opt.step()
        if scheduler is not None:
            sched.step()
        if first_hit is None and loss.item() < 0.01:
            first_hit = i + 1
    return first_hit, loss.item()


def warmup_cosine(opt):
    warmup = 100
    def fn(step):
        if step < warmup:
            return step / warmup
        p = (step - warmup) / (3000 - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


configs = [
    ("SGD", lambda p: torch.optim.SGD(p, lr=0.05)),
    ("SGD+Momentum", lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9)),
    ("Adam", lambda p: torch.optim.Adam(p, lr=0.01)),
    ("Adam+warmup+cos", lambda p: torch.optim.Adam(p, lr=0.01)),
]
for name, mk in configs:
    s = warmup_cosine if "warmup" in name else None
    hit, final = train(mk, scheduler=s)
    hit_s = f"{hit} 步" if hit else "未达到"
    print(f"{name:<16} 首次 < 0.01: {hit_s:<10} 最终 loss {final:.5f}")


# ════════════ 实验 3：学习率扫描 ════════════
print("=" * 62)
print("实验 3：Adam，学习率从 1e-4 扫到 1.0（各 800 步）")

for lr in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
    model = build()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for _ in range(800):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X), Y)
        loss.backward()
        opt.step()
        hist.append(loss.item())
    status = "发散" if not np.isfinite(hist[-1]) or hist[-1] > hist[0] else "收敛"
    print(f"lr={lr:<8} 起步 {hist[0]:.4f} -> 第100步 {hist[99]:.4f} "
          f"-> 第800步 {hist[-1]:.5f}   {status}")


# ════════════ 实验 4：手算 Adam 一步 ════════════
print("=" * 62)
print("实验 4：手算 Adam 的第一步，再和 PyTorch 对账")

w = torch.tensor([1.0], requires_grad=True)
opt = torch.optim.Adam([w], lr=0.01)
# 构造一个让梯度正好等于 0.1 的损失：L = 0.1 * w
loss = 0.1 * w.sum()
loss.backward()
print(f"梯度 g = {w.grad.item():.6f}")
opt.step()
print(f"更新后 w = {w.item():.6f}   位移 = {w.item() - 1.0:.6f}")
print("手算：m=0.01  v=1e-5  m_hat=0.1  v_hat=0.01  ->  位移 = -0.01")