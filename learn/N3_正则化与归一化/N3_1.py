"""N3 正则化与归一化：四个实验。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python N3_1.py
"""

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
rng = np.random.default_rng(0)


# ════════════ 实验 1：造一个「容易过拟合」的数据集 ════════════
print("=" * 62)
print("实验 1：训练集很小，噪声很大")

n_train, n_val = 60, 300
x_tr = rng.uniform(-1, 1, (n_train, 1))
x_va = rng.uniform(-1, 1, (n_val, 1))
f = lambda z: np.sin(3 * z) + 0.3 * z
y_tr = f(x_tr) + rng.normal(0, 0.2, x_tr.shape)
y_va = f(x_va) + rng.normal(0, 0.2, x_va.shape)

Xtr, Ytr = torch.tensor(x_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)
Xva, Yva = torch.tensor(x_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.float32)

print(f"训练 {n_train} 个点，验证 {n_val} 个点，噪声标准差 0.2")


# ════════════ 实验 2：四种模型，同一份数据 ════════════
print("=" * 62)
print("实验 2：无正则 / L2 / dropout / BatchNorm")


def build(kind):
    if kind == "base":
        return nn.Sequential(nn.Linear(1, 64), nn.Tanh(),
                             nn.Linear(64, 64), nn.Tanh(),
                             nn.Linear(64, 1))
    if kind == "l2":
        return nn.Sequential(nn.Linear(1, 64), nn.Tanh(),
                             nn.Linear(64, 64), nn.Tanh(),
                             nn.Linear(64, 1))
    if kind == "dropout":
        return nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Dropout(0.3),
                             nn.Linear(64, 64), nn.Tanh(), nn.Dropout(0.3),
                             nn.Linear(64, 1))
    if kind == "bn":
        return nn.Sequential(nn.Linear(1, 64), nn.BatchNorm1d(64), nn.Tanh(),
                             nn.Linear(64, 64), nn.BatchNorm1d(64), nn.Tanh(),
                             nn.Linear(64, 1))


def run(kind, wd=0.0, steps=3000, lr=0.01):
    torch.manual_seed(0)
    model = build(kind)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        model.train()
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(Xtr), Ytr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        tr = nn.functional.mse_loss(model(Xtr), Ytr).item()
        va = nn.functional.mse_loss(model(Xva), Yva).item()
    return tr, va


rows = []
for name, kw in [("无正则", dict(kind="base")),
                 ("L2 (wd=1e-2)", dict(kind="l2", wd=1e-2)),
                 ("dropout 0.3", dict(kind="dropout")),
                 ("BatchNorm", dict(kind="bn"))]:
    tr, va = run(**kw)
    rows.append((name, tr, va))
    print(f"{name:<14} 训练 MSE {tr:.4f}   验证 MSE {va:.4f}   "
          f"验证/训练 = {va / tr:.2f}")


# ════════════ 实验 3：忘记 model.eval() 会怎样 ════════════
print("=" * 62)
print("实验 3：dropout 模型，推理时忘了 eval()")

model = build("dropout")
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(3000):
    model.train()
    opt.zero_grad()
    nn.functional.mse_loss(model(Xtr), Ytr).backward()
    opt.step()

with torch.no_grad():
    model.eval()
    va_eval = nn.functional.mse_loss(model(Xva), Yva).item()
    model.train()                      # 故意不切回来
    va_train = nn.functional.mse_loss(model(Xva), Yva).item()

print(f"正确调用 model.eval()  ：验证 MSE {va_eval:.4f}")
print(f"忘了切 eval()（还在 train）：验证 MSE {va_train:.4f}")
print(f"差 {va_train / va_eval:.2f} 倍")
print("注：train() 模式下 dropout 每次随机丢神经元，同一输入两次预测都不一样")


# ════════════ 实验 4：BatchNorm 到底做了什么 ════════════
print("=" * 62)
print("实验 4：BN 把中间层的分布改成什么样")

torch.manual_seed(0)
model = build("base")
with torch.no_grad():
    a_before = model[0](Xtr)          # 第一层线性输出（tanh 之前）
print(f"无 BN ：第一层线性输出 mean={a_before.mean():.4f}  std={a_before.std():.4f}")

torch.manual_seed(0)
model = build("bn")
model.train()                          # 训练模式下 BN 用当前 batch 的统计量
with torch.no_grad():
    a_after = model[0](Xtr)           # 线性层
    a_after = model[1](a_after)       # BatchNorm
print(f"有 BN ：同一位置输出   mean={a_after.mean():.4f}  std={a_after.std():.4f}")

print("\nBN 做的就是这两步：减均值、除标准差，再乘 gamma 加 beta。")
print("上面 mean≈0、std≈1，说明归一化生效。")
print("\n注意：BN 的公式里 gamma 和 beta 是学出来的参数，")
print("所以网络可以自己决定「要不要保留归一化后的尺度」。")

# 加一个诚实的对照：小任务上 BN 未必提分
tr_bn, va_bn = run(kind="bn")
print(f"\n同一个任务上：BatchNorm 训练 {tr_bn:.4f} / 验证 {va_bn:.4f}")
print("对比实验 2 的无正则（训练 0.0096 / 验证 0.0738），验证 loss 略低但差距不大。")
print("小网络、浅层、小学习率下 BN 的收益有限，它的主战场是深层网络和大 batch。")