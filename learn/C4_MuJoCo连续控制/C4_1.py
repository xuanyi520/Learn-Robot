"""C4 最小模块：在 Hopper 上采一个连续动作，看高斯策略算出来什么。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C4_1.py
"""

import gymnasium as gym
import torch
import torch.distributions as D

torch.manual_seed(0)
env = gym.make("Hopper-v5")
obs, info = env.reset(seed=0)
print("观测 shape =", obs.shape, "（11 个数：高度、角度、关节角、速度...）")
print("动作空间 =", env.action_space, "（3 个关节力矩，范围 -1 到 1）")

# 最简单的策略：均值全 0，标准差全 1
mean = torch.zeros(3)
std = torch.ones(3)
dist = D.Normal(mean, std)
action = dist.sample()
log_prob = dist.log_prob(action).sum()

print("采样动作 action      =", action.numpy().round(4))
print("动作的对数概率 logπ  =", round(float(log_prob), 6))
obs2, reward, terminated, truncated, info = env.step(action.numpy())
print("走一步后 reward      =", round(float(reward), 4), " 下一次观测 shape =", obs2.shape)
