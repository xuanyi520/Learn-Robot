import numpy as np, torch
imgs = np.zeros((3, 1, 16, 16), dtype=np.float32)
#第一张图片（0、1、2）,因为只有一个通道，所以是通道0,4:8是四行到8行，8:12是8列到12列
imgs[1, 0, 4:8, 8:12] = 1.0
x = torch.tensor(imgs)
print(x.shape)
print(x[1, 0].shape)
#[0, -1]从清单里只挑第0行和最后一行
print(x[1, 0].nonzero()[[0, -1]])