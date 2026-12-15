import numpy as np, torch
imgs = np.zeros((3, 1, 16, 16), dtype=np.float32)
imgs[1, 0, 4:8, 8:12] = 1.0
x = torch.tensor(imgs)
print(x.shape)
print(x[1, 0].shape)
print(x[1, 0].nonzero()[[0, -1]])