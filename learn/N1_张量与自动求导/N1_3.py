import torch

x = torch.tensor(3.0, requires_grad=True)
u = 2*x + 1
z = u ** 2
z.backward()

#item意思是拆掉tensor外壳
print(f"u = {u.item():.1f} z = {z.item():.1f}")
print(f"x.grad = {x.grad.item():.1f}")

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(5.0, requires_grad=True)
f = a * b + a ** 2
f.backward()
print(f"df/da = {a.grad.item():.1f} df/db = {b.grad.item():.1f}")