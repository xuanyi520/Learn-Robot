import numpy as np
import torch

print("=" * 62)
print("实验 4：两个 token 的注意力，手算一个 2×2 的分数矩阵")

# 第 1 组：Q = K = 单位阵，两行对称
q = torch.tensor([[1.0, 0.0],
                  [0.0, 1.0]])
k = q.clone()
d = 2
scores = q @ k.T / np.sqrt(d)
attn = torch.softmax(scores, dim=-1)

print("\n[第 1 组] Q = K = [[1,0],[0,1]]，d = 2")
print("Q·Kᵀ =\n", (q @ k.T).numpy())
print("score = Q·Kᵀ/√d =\n", scores.numpy().round(4))
print("attn = softmax(score) =\n", attn.numpy().round(4))
print("每行和 =", attn.sum(dim=-1).numpy())
print("对角线权重 = [%.4f, %.4f]，非对角线 = [%.4f, %.4f]"
      % (attn[0, 0], attn[1, 1], attn[0, 1], attn[1, 0]))

# 第 2 组：不对称 Q，token 1 的 Q 更大
Q = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
K = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
scores2 = Q @ K.T / np.sqrt(d)
attn2 = torch.softmax(scores2, dim=-1)

print("\n[第 2 组] Q = [[2,0],[0,1]]，K = [[1,0],[0,1]]")
print("Q·Kᵀ =\n", (Q @ K.T).numpy())
print("score =\n", scores2.numpy().round(4))
print("attn  =\n", attn2.numpy().round(4))
print("每行和 =", attn2.sum(dim=-1).numpy())
print(f"token 1 分给自己的权重从 {attn[0,0]:.4f} 涨到 {attn2[0,0]:.4f}")
