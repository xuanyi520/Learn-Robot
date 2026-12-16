import numpy as np
import torch
import torch.nn as nn

#固定numpy、torch的随机性
torch.manual_seed(0)
rng = np.random.default_rng(0)

#第一部分：造数据
def make_batch(n):
    imgs = np.zeros((n, 1, 16, 16), dtype=np.float32)
    #随机抽n个答案
    labels = rng.integers(0, 16, n)
    for i, lab in enumerate(labels):
        r, c = divmod(int(lab), 4)          # 标签 0~15 拆成行号 r、列号 c
        imgs[i, 0, r * 4:(r + 1) * 4, c * 4:(c + 1) * 4] = 1.0
    return torch.tensor(imgs), torch.tensor(labels)

Xtr, Ytr = make_batch(3000) #训练集
Xva, Yva = make_batch(500) #验证结

#第二部分：模型（切patch、加位置、一层transformer、平均、分类头）
class TinyViT(nn.Module):
    def __init__(self, d=32, nhead=4):
        super().__init__()
        # Conv2d 里 stride=4 负责不重叠地切块，32 个 4x4 核负责投影到 d 维
        self.patch = nn.Conv2d(1, d, kernel_size=4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, 16, d))
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead,
                                           dim_feedforward=64, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d, 16)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = t + self.pos
        t = self.enc(t)
        return self.head(t.mean(dim=1))

def train_eval(model, epochs=20, lr=1e-3, bs=128):
      opt = torch.optim.Adam(model.parameters(), lr=lr)
      for ep in range(epochs):
          model.train()
          perm = torch.randperm(len(Xtr))          # 每轮打乱 3000 个样本
          total = 0.0
          for i in range(0, len(Xtr), bs):         # 每批 128 个，约 24 批
              idx = perm[i:i + bs]
              opt.zero_grad()                      # 清空上一批的梯度
              loss = nn.functional.cross_entropy(model(Xtr[idx]), Ytr[idx])
              loss.backward()                      # 反向传播算梯度
              opt.step()                           # Adam 更新参数
              total += loss.item() * len(idx)      # 累加「批 loss × 批大小」，后面求平均
          if (ep + 1) % 5 == 0:                    # 每 5 轮看一次验证准确率
              model.eval()
              with torch.no_grad():
                  va = (model(Xva).argmax(1) == Yva).float().mean().item()
              print(f"epoch {ep + 1:>2}  平均 loss {total / len(Xtr):.4f}  验证准确率 {va:.4f}")

      model.eval()                                 # 训练结束后算最终准确率
      with torch.no_grad():
          tr = (model(Xtr).argmax(1) == Ytr).float().mean().item()
          va = (model(Xva).argmax(1) == Yva).float().mean().item()
      return tr, va


# ---------- 4. 跑起来 ----------
model = TinyViT()
tr, va = train_eval(model, epochs=20)
print(f"最终 训练准确率 {tr:.4f}  验证准确率 {va:.4f}")
