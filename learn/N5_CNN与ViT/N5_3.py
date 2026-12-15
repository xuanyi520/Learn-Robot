import torch
import torch.nn as nn

x = torch.zeros(1, 1, 8, 8)
conv = nn.Conv2d(1, 1, kernel_size=3, padding=0)
conv_pad = nn.Conv2d(1, 1, kernel_size=3, padding=1)
print("padding=0 输出", tuple(conv(x).shape))
print("padding=1 输出", tuple(conv_pad(x).shape))