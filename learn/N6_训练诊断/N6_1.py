"""N6 训练诊断：五个「看起来正常」的坏训练脚本。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python N6_1.py
"""

import numpy as np
import torch
import torch.nn as nn

rng = np.random.default_rng(0)


def make_data(n=400, scale=1.0):
    """两特征、三分类：按 x0 + 0.5*x1 的符号分成三类。"""
    X = rng.normal(0, 1, (n, 2)) * scale
    score = X[:, 0] + 0.5 * X[:, 1]
    y = np.digitize(score, [-0.7, 0.7])
    return X, y


def make_model():
    return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3))


def train(X, y, lr=0.05, steps=400, skip_step=False, verbose=False):
    torch.manual_seed(0)          # 固定初始化，保证输出可复现
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    hist = []
    for i in range(steps):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(Xt), yt)
        loss.backward()
        if not skip_step:                  # 坑 3：漏了这一句，参数从不更新
            opt.step()
        hist.append(loss.item())
    if verbose:
        for i in range(5):
            print(f"    第 {i+1:>2} 步 loss = {hist[i]:.4f}")
    return model, hist, Xt, yt


print("=" * 64)
print("坑 1：打乱数据时只打乱了 X，没打乱 y")


def case1():
    global rng
    rng = np.random.default_rng(0)   # 每个实验独立随机数，保证输出可复现
    X, y = make_data()
    perm = rng.permutation(len(X))
    X_shuf = X[perm]              # 只打乱了特征
    model, hist, Xt, yt = train(X_shuf, y)
    acc = (model(Xt).argmax(1) == yt).float().mean().item()
    print(f"    训练 loss: {hist[0]:.3f} -> {hist[-1]:.3f}")
    print(f"    训练准确率 {acc:.3f}（随机猜是 {1/3:.3f}）")
    print("    -> 现象：loss 降不下去，准确率卡在随机水平")

    print("    检测：打乱前后分别算特征与标签的相关系数")
    r_before = np.corrcoef(X[:, 0], y)[0, 1]        # 同一份数据，打乱之前
    r_after = np.corrcoef(X_shuf[:, 0], y)[0, 1]    # 同一份数据，打乱之后
    print(f"      打乱前 corr(x0, y) = {r_before:+.3f}")
    print(f"      打乱后 corr(x0, y) = {r_after:+.3f}")
    print("      相关性掉到 0 -> 特征和标签对不上，定位成功")

case1()


print("=" * 64)
print("坑 2：输入没归一化，学习率一放大就炸")


def case2():
    global rng
    rng = np.random.default_rng(0)   # 每个实验独立随机数，保证输出可复现
    X, y = make_data(scale=1000.0)     # 特征量级 1000
    print(f"    输入统计：mean={X.mean():.1f}  std={X.std():.1f}")
    model, hist, Xt, yt = train(X, y, lr=0.1, steps=200)
    print(f"    训练 loss: {hist[0]:.3f} -> {hist[10]:.3f} -> {hist[-1]:.3f}")
    print("    -> 现象：loss 先炸成 nan 或者剧烈震荡")

    print("    检测：看梯度范数")
    model = make_model()
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    loss = nn.functional.cross_entropy(model(Xt), yt)
    loss.backward()
    gnorm = sum(p.grad.norm().item() ** 2 for p in model.parameters()) ** 0.5
    print(f"      梯度范数 = {gnorm:.1f}（正常应在 0.1 ~ 10 量级）")

case2()


print("=" * 64)
print("坑 3：忘了写 opt.step()，参数从不更新")


def case3():
    global rng
    rng = np.random.default_rng(0)   # 每个实验独立随机数，保证输出可复现
    X, y = make_data()
    model, hist, Xt, yt = train(X, y, skip_step=True)
    print(f"    训练 loss: {hist[0]:.6f} -> {hist[10]:.6f} -> {hist[-1]:.6f}")
    print("    -> 现象：loss 一步都没变，完全平的一条线")

    print("    检测：训练前后对比参数，看它到底动没动")
    model = make_model()
    before = model[0].weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loss = nn.functional.cross_entropy(model(torch.tensor(X, dtype=torch.float32)),
                                       torch.tensor(y, dtype=torch.long))
    loss.backward()
    # 故意不写 opt.step()
    after = model[0].weight.detach().clone()
    print(f"      梯度存在吗：{model[0].weight.grad is not None}")
    print(f"      参数变化量：{(after - before).abs().max().item():.2e}")
    print("      梯度有、参数没变 -> 漏了 opt.step()")

case3()


print("=" * 64)
print("坑 4：学习率过大")


def case4():
    global rng
    rng = np.random.default_rng(0)   # 每个实验独立随机数，保证输出可复现
    X, y = make_data()
    model, hist, Xt, yt = train(X, y, lr=20.0, steps=100, verbose=True)
    print(f"    训练 loss: {hist[0]:.3f} -> {hist[4]:.3f} -> {hist[-1]:.3f}")
    print("    -> 现象：loss 数量级来回跳（1 位数跳到 3 位数再掉回来）")

    print("    检测：把学习率除 10 再跑一次")
    _, h2, _, _ = train(X, y, lr=2.0, steps=100)
    print(f"      lr=2.0 时最后 loss = {h2[-1]:.4f}")

case4()


print("=" * 64)
print("坑 5：验证集就是训练集，指标虚高")


def case5():
    global rng
    rng = np.random.default_rng(0)   # 每个实验独立随机数，保证输出可复现
    X, y = make_data()
    model, hist, Xt, yt = train(X, y)
    tr_acc = (model(Xt).argmax(1) == yt).float().mean().item()
    Xv, yv = X, y                      # 验证集直接复用训练集
    Xvt = torch.tensor(Xv, dtype=torch.float32)
    yvt = torch.tensor(yv, dtype=torch.long)
    va_acc = (model(Xvt).argmax(1) == yvt).float().mean().item()
    print(f"    训练准确率 {tr_acc:.3f}   验证准确率 {va_acc:.3f}")
    print("    -> 现象：验证和训练一模一样，好得不像真的")

    print("    检测：检查两份数据的索引/内容是否有重叠")
    same = np.array_equal(X, Xv)
    print(f"      np.array_equal(X_train, X_val) = {same}")
    print("      为 True 说明根本没有独立验证集")

case5()


print("=" * 64)
print("正常对照：同一份数据，全部做对")


def healthy():
    global rng
    rng = np.random.default_rng(0)   # 每个实验独立随机数，保证输出可复现
    X, y = make_data()
    Xn = (X - X.mean(0)) / X.std(0)     # 归一化
    idx = rng.permutation(len(X))
    X, y = Xn[idx], y[idx]
    Xtr, ytr = X[:300], y[:300]
    Xva, yva = X[300:], y[300:]
    model, hist, Xt, yt = train(Xtr, ytr, lr=0.05)
    Xvt = torch.tensor(Xva, dtype=torch.float32)
    yvt = torch.tensor(yva, dtype=torch.long)
    print(f"    loss: {hist[0]:.3f} -> {hist[-1]:.3f}")
    print(f"    训练准确率 {(model(Xt).argmax(1) == yt).float().mean():.3f}   "
          f"验证准确率 {(model(Xvt).argmax(1) == yvt).float().mean():.3f}")

healthy()

print("=" * 64)
print("判据：学习率上限是 2/lambda，用二次损失验证")

lam = 100.0
for lr in [0.005, 0.01, 0.019, 0.021]:
    w = 1.0
    for _ in range(30):
        w = w - lr * lam * w          # L(w) = lam/2 * w^2 的梯度下降
    print(f"lam={lam}  lr={lr:<6}  1-lr*lam={1 - lr * lam:+.3f}  30 步后 w={w:.3e}")
