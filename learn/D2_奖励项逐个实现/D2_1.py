"""D2 最小模块：给一个具体状态算 8 个奖励项和加权和。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python D2_1.py
"""

import numpy as np

W = {"track_joint": 2.0, "track_vel": 0.5, "height": 0.5, "alive": 1.0,
     "foot_contact": 0.2, "torque": 0.05, "torque_rate": 0.1, "joint_limit": 0.5}

def reward_terms(q, q_ref, qvel, qvel_ref, height, foot_z, action, prev_action):
    e_q = q - q_ref
    e_v = qvel - qvel_ref
    return {
        "track_joint": float(np.exp(-2.0 * np.mean(e_q ** 2))),
        "track_vel": float(np.exp(-0.5 * np.mean(e_v ** 2))),
        "height": float(np.exp(-5.0 * (height - 1.25) ** 2)),
        "alive": 1.0,
        "foot_contact": 1.0 if foot_z < 0.05 else 0.0,
        "torque": float(-np.mean(action ** 2)),
        "torque_rate": float(-np.mean((action - prev_action) ** 2)),
        "joint_limit": float(-np.sum(np.maximum(0.0, np.abs(q) - 1.0) ** 2)),
    }

q = np.array([0.2, -0.1, 0.3]); q_ref = np.array([0.0, 0.0, 0.3])
qvel = np.array([0.1, 0.2, 0.0]); qvel_ref = np.array([0.2, 0.1, 0.05])
action = np.array([0.2, -0.1, 0.4]); prev_action = np.array([0.1, 0.0, 0.2])

terms = reward_terms(q, q_ref, qvel, qvel_ref, 1.20, 0.01, action, prev_action)
total = 0.0
for k in W:
    part = W[k] * terms[k]
    total += part
    print(f"{k:<12} term={terms[k]:+.4f}  w={W[k]:<5}  贡献={part:+.4f}")
print(f"总奖励 = {total:.4f}")
