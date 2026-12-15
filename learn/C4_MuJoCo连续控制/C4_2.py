"""C4 完整脚本：手写连续动作 PPO + 并行环境，训 Hopper 走路。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C4_2.py

本机实测（RTX 5060 笔记本，CPU 上跑网络）：约 10–12 分钟。
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.distributions as D
from gymnasium.vector import SyncVectorEnv

torch.manual_seed(0)
np.random.seed(0)
N_ENVS = 8
ROLLOUT = 256          # 每个环境一次采 256 步 -> 一批 2048 步


class ContinuousActorCritic(nn.Module):
    def __init__(self, obs_dim=11, act_dim=3, hidden=64):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.zeros(act_dim))   # 可学习的标准差（取 log）

    def forward(self, x):
        h = self.shared(x)
        mean = self.actor(h)
        std = self.log_std.exp()
        return mean, std, self.critic(h).squeeze(-1)


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """rewards/values/dones: [T, N]；values 长度 T+1。
    逐步沿时间反向递推：δ_t = r_t + γ·V_{t+1} - V_t，A_t = δ_t + γλ·A_{t+1}。"""
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        next_v = values[t + 1]
        delta = rewards[t] + gamma * next_v * (1 - dones[t]) - values[t]
        last = delta + gamma * lam * (1 - dones[t]) * last
        adv[t] = last
    returns = adv + values[:T]
    return adv, returns


def make_vec_env(n):
    return SyncVectorEnv([lambda: gym.make("Hopper-v5") for _ in range(n)])


def train(total_steps=1_000_000, epochs=10, minibatch=256, gamma=0.99, lam=0.95,
          clip_eps=0.2, lr=3e-4, ent_coef=0.0, vf_coef=0.5, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    venv = make_vec_env(N_ENVS)
    model = ContinuousActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    obs, _ = venv.reset(seed=0)
    ep_rewards = np.zeros(N_ENVS)
    recent = []
    steps_done = 0
    iters = total_steps // (N_ENVS * ROLLOUT)

    for it in range(iters):
        obs_buf = np.zeros((ROLLOUT, N_ENVS, 11), dtype=np.float32)
        act_buf = np.zeros((ROLLOUT, N_ENVS, 3), dtype=np.float32)
        logp_buf = np.zeros((ROLLOUT, N_ENVS), dtype=np.float32)
        rew_buf = np.zeros((ROLLOUT, N_ENVS), dtype=np.float32)
        done_buf = np.zeros((ROLLOUT, N_ENVS), dtype=np.float32)
        val_buf = np.zeros((ROLLOUT, N_ENVS), dtype=np.float32)

        for t in range(ROLLOUT):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                mean, std, value = model(obs_t)
                dist = D.Normal(mean, std)
                action = dist.sample()
                logp = dist.log_prob(action).sum(-1)
            action_np = action.numpy()
            next_obs, reward, terminated, truncated, _ = venv.step(action_np)
            done = np.logical_or(terminated, truncated).astype(np.float32)
            obs_buf[t] = obs; act_buf[t] = action_np; logp_buf[t] = logp.numpy()
            rew_buf[t] = reward; done_buf[t] = done; val_buf[t] = value.numpy()
            ep_rewards += reward
            for i in np.where(done > 0)[0]:
                recent.append(ep_rewards[i]); ep_rewards[i] = 0
            obs = next_obs
            steps_done += N_ENVS

        with torch.no_grad():
            _, _, last_v = model(torch.tensor(obs, dtype=torch.float32))
        values_ext = np.concatenate([val_buf, last_v.numpy()[None, :]], axis=0)
        adv, returns = compute_gae(rew_buf, values_ext, done_buf, gamma, lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        b_obs = torch.tensor(obs_buf.reshape(-1, 11), dtype=torch.float32)
        b_act = torch.tensor(act_buf.reshape(-1, 3), dtype=torch.float32)
        b_logp = torch.tensor(logp_buf.reshape(-1), dtype=torch.float32)
        b_adv = torch.tensor(adv.reshape(-1), dtype=torch.float32)
        b_ret = torch.tensor(returns.reshape(-1), dtype=torch.float32)
        batch = b_obs.shape[0]

        for _ in range(epochs):
            perm = rng.permutation(batch)
            for start in range(0, batch, minibatch):
                idx = perm[start:start + minibatch]
                mean, std, value = model(b_obs[idx])
                dist = D.Normal(mean, std)
                logp = dist.log_prob(b_act[idx]).sum(-1)
                ratio = torch.exp(logp - b_logp[idx])
                unclipped = ratio * b_adv[idx]
                clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * b_adv[idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(value, b_ret[idx])
                entropy = dist.entropy().sum(-1).mean()
                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                opt.zero_grad()
                loss.backward()
                opt.step()

        if (it + 1) % 20 == 0:
            avg = np.mean(recent[-10:]) if len(recent) >= 10 else np.nan
            print(f"    step={steps_done:>7}  最近回合得分 = {avg:.1f}  最近 {len(recent)} 回合")

    # 评估 5 回合（确定性：用均值动作，不用 tanh，直接 clamp 到 [-1,1]）
    eval_env = gym.make("Hopper-v5")
    scores = []
    for ep in range(5):
        o, _ = eval_env.reset(seed=500 + ep)
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                mean, _, _ = model(torch.tensor(o, dtype=torch.float32)[None])
            a = np.clip(mean.numpy()[0], -1.0, 1.0)
            o, r, te, tr, _ = eval_env.step(a)
            total += r
            done = te or tr
        scores.append(total)
    return recent, scores


print("连续动作 PPO 训练 Hopper（8 并行环境，1M 步）")
recent, scores = train()
print("评估 5 回合得分 =", [round(s, 1) for s in scores])
print("平均 =", round(float(np.mean(scores)), 1))
