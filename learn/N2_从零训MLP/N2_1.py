"""N2 一个 MLP 从零训到稳：四个实验。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python N2_1.py
"""

import numpy as np
import torch

torch.manual_seed(0)
rng = np.random.default_rng(0)


# ════════════ 实验 1：造数据 ════════════
print("=" * 60)
print("实验 1：造一份合成数据")
print("目标函数：f(x) = sin(2x) + 0.5x，x 在 [-2, 2]")

n = 200
x_np = np.linspace(-2.0, 2.0, n).reshape(-1, 1)
t_np = np.sin(2 * x_np) + 0.5 * x_np + rng.normal(0, 0.05, x_np.shape)

print(f"样本数 = {n}   x.shape = {x_np.shape}   t.shape = {t_np.shape}")
print(f"t 的范围 [{t_np.min():.3f}, {t_np.max():.3f}]")


# ════════════ 实验 2：手写反向传播 vs autograd ════════════
print("=" * 60)
print("实验 2：一个隐藏层的 MLP，手推梯度 vs autograd")

H = 16
W1 = rng.normal(0, 0.5, (H, 1))
b1 = np.zeros((H, 1))
W2 = rng.normal(0, 0.5, (1, H))
b2 = np.zeros((1, 1))

# ── 手写前向 ──
x0 = 0.7
t0 = np.sin(2 * x0) + 0.5 * x0
z1 = W1 * x0 + b1                    # (H,1)
h = np.tanh(z1)                      # (H,1)
y = W2 @ h + b2                      # (1,1)
loss = 0.5 * (y - t0) ** 2           # 标量

# ── 手写反向：从 loss 往回走 ──
dy = (y - t0)                        # dL/dy, (1,1)
dW2 = dy @ h.T                       # (1,H)
db2 = dy
dh = W2.T @ dy                       # (H,1)
dz1 = dh * (1 - h ** 2)              # tanh 的导数
dW1 = dz1 * x0                       # (H,1)
db1 = dz1

# ── autograd 算同一组梯度 ──
W1t = torch.tensor(W1, requires_grad=True)
b1t = torch.tensor(b1, requires_grad=True)
W2t = torch.tensor(W2, requires_grad=True)
b2t = torch.tensor(b2, requires_grad=True)
a = torch.tensor(x0)
tgt = torch.tensor(t0)
yy = W2t @ torch.tanh(W1t * a + b1t) + b2t
ll = 0.5 * (yy - tgt) ** 2
ll.backward()

pairs = {
    "dW1": (dW1, W1t.grad.numpy()),
    "db1": (db1, b1t.grad.numpy()),
    "dW2": (dW2, W2t.grad.numpy()),
    "db2": (db2, b2t.grad.numpy()),
}
for k, (mine, auto) in pairs.items():
    print(f"{k}: 手推最大绝对值 {np.abs(mine).max():.6f}   "
          f"与 autograd 最大差 {np.abs(mine - auto).max():.2e}")


# ════════════ 实验 3：写训练循环 ════════════
print("=" * 60)
print("实验 3：用 autograd 训练，看 loss 怎么降")


def make_model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(1, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 1),
    )


def train(lr, steps=2000, seed=0):
    model = make_model(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    x = torch.tensor(x_np, dtype=torch.float32)
    t = torch.tensor(t_np, dtype=torch.float32)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        pred = model(x)
        loss = torch.nn.functional.mse_loss(pred, t)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


losses = train(0.1)
print(f"lr=0.1  初始 loss {losses[0]:.6f}  ->  2000 步后 {losses[-1]:.6f}")
print(f"        前 100 步下降比例 {losses[0] / losses[99]:.2f} 倍")
print(f"        最终预测与真值最大误差：", end="")
model = make_model()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
x = torch.tensor(x_np, dtype=torch.float32)
t = torch.tensor(t_np, dtype=torch.float32)
for _ in range(2000):
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(model(x), t)
    loss.backward()
    opt.step()
with torch.no_grad():
    err = (model(x) - t).abs().max().item()
print(f"{err:.4f}")


# ════════════ 实验 4：学习率选错会怎样 ════════════
print("=" * 60)
print("实验 4：同一个网络，三个学习率")

for lr in [1e-3, 1e-1, 1.0]:
    ls = train(lr, steps=300)
    head = f"{ls[0]:.4f} -> {ls[99]:.4f} -> {ls[-1]:.4f}"
    status = "发散" if not np.isfinite(ls[-1]) or ls[-1] > ls[0] else "收敛"
    print(f"lr={lr:>6}   loss: {head}   {status}")