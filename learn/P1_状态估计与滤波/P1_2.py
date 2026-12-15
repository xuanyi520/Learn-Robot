"""P1 完整脚本：用卡尔曼滤波从带噪位置估计速度，对比原始差分。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python P1_2.py
"""

import numpy as np

dt = 0.02
N = 500
sigma = 0.05                 # 位置测量噪声标准差 (m)
v_true = 1.0                 # 真实速度 (m/s)
x_true = v_true * np.arange(N) * dt

rng = np.random.default_rng(0)
z = x_true + rng.normal(0, sigma, N)        # 带噪位置观测

# 原始差分求速度 v_diff = (z_k - z_{k-1}) / dt
v_diff = np.diff(z) / dt

# 卡尔曼滤波（常速度模型）
F = np.array([[1.0, dt], [0.0, 1.0]])
H = np.array([[1.0, 0.0]])
Q = np.diag([1e-6, 1e-4])
R = np.array([[sigma ** 2]])
x = np.array([[z[0]], [0.0]])
P = np.array([[sigma ** 2, 0.0], [0.0, 1.0]])
v_kf = np.zeros(N)
x_kf = np.zeros(N)
for k in range(N):
    x = F @ x
    P = F @ P @ F.T + Q
    y = np.array([[z[k]]]) - H @ x
    S = (H @ P @ H.T + R).item()
    K = P @ H.T / S
    x = x + K * y
    P = (np.eye(2) - K @ H) @ P
    v_kf[k] = x[1, 0]
    x_kf[k] = x[0, 0]

v_diff_true = v_diff - v_true
v_kf_true = v_kf - v_true

print("原始差分 速度 RMSE =", round(float(np.sqrt(np.mean(v_diff_true ** 2))), 4), "m/s")
print("卡尔曼   速度 RMSE =", round(float(np.sqrt(np.mean(v_kf_true ** 2))), 4), "m/s")
print("理论差分噪声标准差 sqrt(2)*σ/dt =", round(float(np.sqrt(2) * sigma / dt), 4), "m/s")
print("稳态卡尔曼增益 K =", np.round(K.T, 4))
print("稳态位置方差 P00 =", round(float(P[0, 0]), 6), " 速度方差 P11 =", round(float(P[1, 1]), 6))
print("位置 RMSE：原始观测 =", round(float(np.sqrt(np.mean((x_true - z) ** 2))), 4),
      " 卡尔曼估计 =", round(float(np.sqrt(np.mean((x_true - x_kf) ** 2))), 4))
