"""C5 最小模块：给一条动作序列算「快」奖励和「稳」奖励。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C5_1.py
"""

import numpy as np

# 模拟 5 步的动作（3 个关节），第 3 步突然抖了一下
actions = np.array([
    [0.2, 0.1, -0.3],
    [0.2, 0.1, -0.3],
    [0.2, 0.1, -0.3],
    [0.8, -0.6, 0.5],
    [0.2, 0.1, -0.3],
])
# 假设每步前进速度奖励都是 1.5
speed_reward = 1.5

w_torque = 0.01       # 力矩平方惩罚权重
w_smooth = 0.10       # 动作变化率惩罚权重

torque_cost = np.mean(actions ** 2)                       # mean(a²)
diff_cost = np.mean((actions[1:] - actions[:-1]) ** 2)    # mean((a_t - a_{t-1})²)
r_fast = speed_reward
r_stable = speed_reward - w_torque * torque_cost - w_smooth * diff_cost

print(f"力矩平方均值 torque_cost = {torque_cost:.4f}")
print(f"动作变化率平方均值 diff_cost = {diff_cost:.4f}")
print(f"快组奖励 r_fast   = {r_fast:.4f}")
print(f"稳组奖励 r_stable = {r_stable:.4f}   （扣了 {r_fast - r_stable:.4f}，占 {100*(r_fast-r_stable)/r_fast:.1f}%）")
