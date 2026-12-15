"""P4 最小模块：一阶执行器滞后随频率的幅值衰减和相位滞后。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python P4_1.py
"""

import numpy as np

f_bw = 10.0                         # 执行器带宽 10 Hz（-3dB 点）
tau = 1.0 / (2 * np.pi * f_bw)      # 一阶系统时间常数

print("带宽 f_bw =", f_bw, "Hz  tau =", round(tau, 5), "s")
for f in [0.5, 1.0, 2.0, 5.0, 10.0]:
    w = 2 * np.pi * f
    mag = 1.0 / np.sqrt(1 + (w * tau) ** 2)
    phase_deg = np.degrees(np.arctan(w * tau))
    print(f"f={f:>4} Hz  幅值比={mag:.4f}  相位滞后={phase_deg:.2f} 度")
