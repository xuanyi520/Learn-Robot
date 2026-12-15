"""C3 完整脚本：手写 PPO（clip + GAE + 熵）解 CartPole。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C3_2.py
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=4, act_dim=2, hidden=64):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.actor(h), self.critic(h).squeeze(-1)


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """GAE：A_t = δ_t + (γλ)·δ_{t+1} + ... ，δ_t = r_t + γV_{t+1} - V_t"""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        next_value = values[t + 1] if t + 1 < T else 0.0
        # dones[t] 表示这一步之后回合是否结束（终止或截断，简化处理）
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        last = delta + gamma * lam * (1 - dones[t]) * last
        adv[t] = last
    returns = adv + values[:T]
    return adv, returns


def train(use_clip=True, total_steps=40000, rollout=256, epochs=10,
          minibatch=64, gamma=0.99, lam=0.95, clip_eps=0.2,
          lr=3e-3, ent_coef=0.01, vf_coef=0.5, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = gym.make("CartPole-v1")
    model = ActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    obs, _ = env.reset(seed=0)
    ep_returns, ep_len = [], 0
    history = []
    steps_done = 0

    while steps_done < total_steps:
        obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
        for _ in range(rollout):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                logits, value = model(obs_t)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)
            next_obs, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            obs_buf.append(obs); act_buf.append(action.item()); logp_buf.append(logp.item())
            rew_buf.append(reward); done_buf.append(float(done)); val_buf.append(value.item())
            ep_len += 1
            if done:
                ep_returns.append(ep_len); ep_len = 0
                next_obs, _ = env.reset()
            obs = next_obs
            steps_done += 1

        # 批末状态的价值，用来算最后一步的 TD 误差
        with torch.no_grad():
            _, last_val = model(torch.tensor(obs, dtype=torch.float32))
        values_ext = np.array(val_buf + [last_val.item()], dtype=np.float32)
        adv, returns = compute_gae(rew_buf, values_ext, done_buf, gamma, lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.tensor(np.array(obs_buf), dtype=torch.float32)
        act_t = torch.tensor(act_buf, dtype=torch.long)
        old_logp_t = torch.tensor(logp_buf, dtype=torch.float32)
        adv_t = torch.tensor(adv, dtype=torch.float32)
        ret_t = torch.tensor(returns, dtype=torch.float32)

        indices = np.arange(rollout)
        for _ in range(epochs):
            rng.shuffle(indices)
            for start in range(0, rollout, minibatch):
                idx = indices[start:start + minibatch]
                logits, value = model(obs_t[idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act_t[idx])
                ratio = torch.exp(logp - old_logp_t[idx])
                if use_clip:
                    unclipped = ratio * adv_t[idx]
                    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t[idx]
                    policy_loss = -torch.min(unclipped, clipped).mean()
                else:
                    policy_loss = -(ratio * adv_t[idx]).mean()
                value_loss = nn.functional.mse_loss(value, ret_t[idx])
                entropy = dist.entropy().mean()
                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                opt.step()

        if len(ep_returns) >= 5 and (steps_done // rollout) % 20 == 0:
            history.append((steps_done, float(np.mean(ep_returns[-10:]))))
            print(f"    steps={steps_done:>6}  最近 10 回合平均分 = {np.mean(ep_returns[-10:]):.1f}")

    # 评估 10 回合（不训练）
    eval_scores = []
    for ep in range(10):
        obs, _ = env.reset(seed=1000 + ep)
        done, score = False, 0
        while not done:
            with torch.no_grad():
                logits, _ = model(torch.tensor(obs, dtype=torch.float32))
            action = int(torch.argmax(logits))
            obs, r, terminated, truncated, _ = env.step(action)
            score += int(r)
            done = terminated or truncated
        eval_scores.append(score)
    return history, eval_scores


print("PPO（clip，use_clip=True）")
hist, scores = train(use_clip=True)
print(f"评估 10 回合：平均 = {np.mean(scores):.1f}  最低 = {min(scores)}  满分回合 = {sum(s == 500 for s in scores)}/10")

print("\n对照：去掉 clip（use_clip=False）")
hist2, scores2 = train(use_clip=False)
print(f"评估 10 回合：平均 = {np.mean(scores2):.1f}  最低 = {min(scores2)}  满分回合 = {sum(s == 500 for s in scores2)}/10")
