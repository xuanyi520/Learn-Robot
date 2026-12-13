import numpy as np
import torch

x = torch.tensor([[1.0, 2.0, 3.0],
                 [4.0, 5.0, 6.0]])
print(f"shape = {tuple(x.shape)} dtype = {x.dtype} device = {x.device}")

w = torch.zeros(3, 4)
print(f"(x @ w).shape = {tuple((x @ w).shape)}")

#numpy 和 tensor 可以共享一块内存
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)
arr[0] = 99.0
print(t)