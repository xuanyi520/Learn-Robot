"""P2 最小模块：算一次阻抗控制力矩，并走一步质量-弹簧-阻尼动力学。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python P2_1.py
"""

import numpy as np

m = 1.0                         # 等效质量 1 kg
dt = 0.001                      # 步长 1 ms
x, v = 0.1, 0.0                 # 当前位置 0.1 m，速度 0
x_target = 0.0
K = 100.0                       # 期望刚度 N/m
D = 20.0                        # 期望阻尼 N·s/m（临界阻尼）
f_ext = 5.0                     # 外部推力 5 N

u = K * (x_target - x) - D * v  # 阻抗控制律
a = (u + f_ext) / m

print("阻抗力矩 u =", round(u, 4), "N")
print("加速度 a   =", round(a, 4), "m/s²")
print("下一步 v   =", round(v + a * dt, 6), "m/s")
print("下一步 x   =", round(x + (v + a * dt) * dt, 6), "m")
