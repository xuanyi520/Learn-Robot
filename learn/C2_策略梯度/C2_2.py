"""C2 完整脚本：手写 REINFORCE（带基线）解 CartPole。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C2_2.py
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)
env = gym.make("CartPole-v1")


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


def train(gamma=0.99, lr=1e-2, episodes=800, use_baseline=True, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    scores = []

    for ep in range(episodes):
        obs, info = env.reset(seed=ep % 100)
        log_probs, rewards = [], []
        while True:
            logits = policy(torch.tensor(obs, dtype=torch.float32))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            obs, reward, terminated, truncated, info = env.step(action.item())
            rewards.append(reward)
            if terminated or truncated:
                break
        scores.append(len(rewards))

        # G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32)
        if use_baseline:
            returns = returns - returns.mean()      # 减基线，不改变期望

        loss = -(torch.stack(log_probs) * returns).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (ep + 1) % 100 == 0:
            print(f"    第 {ep+1:>3} 回合  最近 20 回合平均分 = {np.mean(scores[-20:]):.1f}  最高 = {max(scores[-20:]):.0f}")
    return scores


print("REINFORCE + 基线（γ=0.99, lr=1e-2）")
scores = train()
print("最后 20 回合平均分 =", round(float(np.mean(scores[-20:])), 1), "  第一个满分回合 =", next((i + 1 for i, s in enumerate(scores) if s == 500), None))

print("\n对照：不带基线")
scores_no = train(use_baseline=False, seed=0)
print("最后 20 回合平均分 =", round(float(np.mean(scores_no[-20:])), 1))
