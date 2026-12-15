"""P2 完整脚本：让 1 kg 物体按指定刚度被 5 N 的力推动，记录稳态位移和超调。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python P2_2.py
"""

import numpy as np


def simulate(K, D_ratio=1.0, f_ext=5.0, T=3.0, dt=0.001, m=1.0):
    """阻抗控制：u = K·(0 - x) - D·v，t≥0.5 s 后施加恒定外力 f_ext。"""
    D = D_ratio * 2.0 * np.sqrt(K * m)     # D_ratio=1 为临界阻尼
    x, v = 0.0, 0.0
    xs = []
    for i in range(int(T / dt)):
        t = i * dt
        u = K * (0.0 - x) - D * v
        force = f_ext if t >= 0.5 else 0.0
        a = (u + force) / m
        v += a * dt
        x += v * dt
        xs.append(x)
    xs = np.array(xs)
    t = np.arange(len(xs)) * dt
    steady = float(np.mean(xs[t > 2.5]))
    peak = float(np.max(xs[t >= 0.5]))
    return steady, peak, D


print("外力 F = 5 N，目标刚度 K 与稳态位移理论值 F/K 对比（临界阻尼 D=2√(Km)）")
print(f"{'K (N/m)':>8}{'D':>8}{'稳态位移(m)':>12}{'理论 F/K':>10}{'峰值(m)':>10}")
for K in [25.0, 100.0, 400.0]:
    steady, peak, D = simulate(K)
    print(f"{K:>8.0f}{D:>8.1f}{steady:>12.4f}{5.0/K:>10.4f}{peak:>10.4f}")

print("\n阻尼比 D_ratio 的影响（K=100 N/m）")
print(f"{'D_ratio':>8}{'D':>8}{'稳态位移':>10}{'峰值/稳态':>10}")
for dr in [0.2, 0.5, 1.0, 2.0]:
    steady, peak, D = simulate(100.0, D_ratio=dr)
    print(f"{dr:>8.1f}{D:>8.1f}{steady:>10.4f}{peak/steady:>10.4f}")
