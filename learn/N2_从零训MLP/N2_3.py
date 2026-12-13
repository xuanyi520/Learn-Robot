from regex import F
import torch

a = torch.tensor(0.7, requires_grad=True)
w1 = torch.tensor(0.5, requires_grad=True)
w2 = torch.tensor(2.0, requires_grad=True)
t = torch.tensor(1.0)

y = w2 * torch.tanh(w1 * a)
loss = 0.5 * (y - t) ** 2
loss.backward()

print(f"loss = {loss.item():.6f}")
print(f"dw1 = {w1.grad.item():.6f} dw2 = {w2.grad.item():.6f}")