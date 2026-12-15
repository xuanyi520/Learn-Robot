import torch

Q = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
K = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
d = 2

score = Q @ K.T / (d ** 0.5)
attn = torch.softmax(score, dim=-1)
print("score =\n", score.numpy().round(4))
print("attn  =\n", attn.numpy().round(4))
print("每行和 =", attn.sum(dim=-1).numpy())