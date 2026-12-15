"""P1 最小模块：一维卡尔曼滤波的预测 + 更新各一步。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python P1_1.py
"""

import numpy as np

dt = 0.02
F = np.array([[1.0, dt], [0.0, 1.0]])   # 状态 [位置, 速度] 的常速度模型
H = np.array([[1.0, 0.0]])              # 只测位置
Q = np.diag([1e-6, 1e-4])               # 过程噪声协方差
R = np.array([[0.01]])                  # 测量噪声方差 (σ=0.1 m)

x = np.array([[0.0], [1.0]])            # 初始状态估计：位置 0，速度 1
P = np.eye(2) * 0.5                     # 初始协方差

# 预测：x = F x; P = F P Fᵀ + Q
x_pred = F @ x
P_pred = F @ P @ F.T + Q

# 观测到位置 z = 0.12
z = np.array([[0.12]])
y = z - H @ x_pred                      # 新息（测量 - 预测）
S = (H @ P_pred @ H.T + R).item()       # 新息方差
K = P_pred @ H.T / S                    # 卡尔曼增益
x_post = x_pred + K * y                 # 更新状态
P_post = (np.eye(2) - K @ H) @ P_pred   # 更新协方差

print("预测位置 =", round(float(x_pred[0, 0]), 6), " 预测速度 =", round(float(x_pred[1, 0]), 6))
print("卡尔曼增益 K =", np.round(K.T, 6))
print("更新后位置 =", round(float(x_post[0, 0]), 6), " 更新后速度 =", round(float(x_post[1, 0]), 6))
print("更新后位置方差 =", round(float(P_post[0, 0]), 6))
