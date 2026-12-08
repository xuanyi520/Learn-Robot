"""N5 CNN 与 ViT：三个实验。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python N5_1.py
"""

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
rng = np.random.default_rng(0)


# ════════════ 实验 1：造一个「方块在哪」的任务 ════════════
print("=" * 62)
print("实验 1：16×16 的图里放一个 4×4 的白块，判断它在 4×4 网格的哪一格")


def make_batch(n):
    imgs = np.zeros((n, 1, 16, 16), dtype=np.float32)
    labels = rng.integers(0, 16, n)
    for i, lab in enumerate(labels):
        r, c = divmod(int(lab), 4)
        imgs[i, 0, r * 4:(r + 1) * 4, c * 4:(c + 1) * 4] = 1.0
    return torch.tensor(imgs), torch.tensor(labels)


Xtr, Ytr = make_batch(3000)
Xva, Yva = make_batch(500)
print(f"训练 {tuple(Xtr.shape)}  验证 {tuple(Xva.shape)}  类别数 16")
print(f"第一张图的标签 = {Ytr[0].item()}，白块所在行 = {Ytr[0].item() // 4}，列 = {Ytr[0].item() % 4}")


# ════════════ 实验 2：CNN 与 ViT 的结构与参数量 ════════════
print("=" * 62)
print("实验 2：两个网络，各有多少参数")


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 16),
        )

    def forward(self, x):
        return self.net(x)


class TinyViT(nn.Module):
    def __init__(self, d=32, nhead=4):
        super().__init__()
        self.patch = nn.Conv2d(1, d, kernel_size=4, stride=4)   # 16x16 -> 4x4 patches
        self.pos = nn.Parameter(torch.zeros(1, 16, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead,
                                           dim_feedforward=64, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d, 16)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)            # (B,16,d)
        t = t + self.pos
        t = self.enc(t)
        return self.head(t.mean(dim=1))


cnn = CNN()
vit = TinyViT()
print(f"CNN    参数量 {sum(p.numel() for p in cnn.parameters()):>6}")
print(f"ViT    参数量 {sum(p.numel() for p in vit.parameters()):>6}")


# ════════════ 实验 3：训练两边，比准确率 ════════════
print("=" * 62)
print("实验 3：CNN 5 个 epoch 就够，ViT 要 20 个")


def train_eval(model, epochs=5, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        tr_acc = (model(Xtr).argmax(1) == Ytr).float().mean().item()
        va_acc = (model(Xva).argmax(1) == Yva).float().mean().item()
    return tr_acc, va_acc, loss.item()


for name, epochs in [("CNN", 5), ("ViT", 5), ("ViT", 20)]:
    torch.manual_seed(0)
    model = CNN() if name == "CNN" else TinyViT()
    tr, va, last = train_eval(model, epochs=epochs)
    print(f"{name:<4} 训 {epochs:>2} epoch   训练准确率 {tr:.4f}   验证准确率 {va:.4f}   "
          f"最后一批 loss {last:.4f}")


# ════════════ 实验 4：注意力在算谁和谁的相似度 ════════════
print("=" * 62)
print("实验 4：两个 token 的注意力，手算一个 2×2 的分数矩阵")

q = torch.tensor([[1.0, 0.0],
                  [0.0, 1.0]])
k = q.clone()
scores = q @ k.T / np.sqrt(2)
attn = torch.softmax(scores, dim=-1)
print("Q = K = [[1,0],[0,1]]，d = 2")
print("score = Q·Kᵀ/√d =")
print(scores)
print("softmax 后，每行加起来 =", attn.sum(dim=-1).tolist())
print("对角线的分数更高，所以每个 token 分给自己的注意力更多（约 0.67），")
print("分给对方的约 0.33。相似度越高，分到的注意力越多。")