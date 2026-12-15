"""C1 最小模块：随机策略在 CartPole 上能撑几步。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C1_1.py
"""

import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1")
rng = np.random.default_rng(0)

lengths = []
for ep in range(20):
    obs, info = env.reset(seed=ep)
    total = 0
    while True:
        action = int(rng.integers(2))          # 左 0 或 右 1，闭眼随机选
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward                         # 每活一步 +1
        if terminated or truncated:
            break
    lengths.append(total)

print("随机策略 20 回合：平均 =", round(float(np.mean(lengths)), 2),
      "最长 =", max(lengths), "最短 =", min(lengths))
