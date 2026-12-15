"""C1 完整脚本：把 CartPole 拆成 MDP 五元组，对比随机策略和规则策略。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C1_2.py
"""

import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1")
print("观测空间:", env.observation_space)
print("动作空间:", env.action_space)


def run_episode(policy, seed, gamma=0.99):
    """跑一回合，返回总得分和折扣回报 G0。"""
    obs, info = env.reset(seed=seed)
    rewards = []
    while True:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            break
    # G0 = r0 + γ·r1 + γ²·r2 + ...
    G0 = sum(gamma ** k * r for k, r in enumerate(rewards))
    return len(rewards), G0, rewards


def random_policy(obs):
    return int(np.random.default_rng(int(abs(obs[0]) * 1e6) % 1000).integers(2))


def rule_policy(obs):
    """规则：杆往右倒（角度 > 0）就往右推，反之往左推。"""
    angle, ang_vel = obs[2], obs[3]
    return 1 if angle + 0.1 * ang_vel > 0 else 0


print("\n[1] 随机策略 30 回合")
rng = np.random.default_rng(0)
random_lengths = []
for ep in range(30):
    length, G0, _ = run_episode(lambda obs: int(rng.integers(2)), seed=ep)
    random_lengths.append(length)
print(f"    平均长度 = {np.mean(random_lengths):.2f}  标准差 = {np.std(random_lengths):.2f}")

print("\n[2] 规则策略 30 回合")
rule_lengths = []
for ep in range(30):
    length, G0, _ = run_episode(rule_policy, seed=ep)
    rule_lengths.append(length)
print(f"    平均长度 = {np.mean(rule_lengths):.2f}  满分(500)回合 = {sum(x == 500 for x in rule_lengths)}/30")

print("\n[3] 一条轨迹的折扣回报（规则策略，seed=0，γ=0.99）")
length, G0, rewards = run_episode(rule_policy, seed=0, gamma=0.99)
print(f"    长度 = {length}, 奖励序列前 10 项 = {rewards[:10]}")
G0_9 = sum(0.9 ** k * r for k, r in enumerate(rewards))
print(f"    γ=0.99 -> G0 = {G0:.4f}")
print(f"    γ=0.90 -> G0 = {G0_9:.4f}")

print("\n[4] 折扣因子 γ 的有效视野 1/(1-γ)")
for gamma in [0.5, 0.9, 0.99, 0.999]:
    print(f"    γ = {gamma:<5} -> 有效视野 = {1 / (1 - gamma):.1f} 步")
