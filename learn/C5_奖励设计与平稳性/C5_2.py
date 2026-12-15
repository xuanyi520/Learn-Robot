"""C5 完整脚本：同一套 PPO，换两套奖励，对比「走得快」和「走得稳」。

fast  ：Hopper 原始奖励（活一步 +1，再给前进速度奖励）
stable：原始奖励 - w_torque·mean(a²) - w_smooth·mean(Δa²)，且前 1/3 步惩罚权重从 0 线性升到满
        权重用 mean 算（3 个关节平均），和 C5_1 的手算口径一致。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C5_2.py

本机实测：两组各 150k 步，约 4–5 分钟。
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
ROLLOUT = 256


class ContinuousActorCritic(nn.Module):
    def __init__(self, obs_dim=11, act_dim=3, hidden=64):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, x):
        h = self.shared(x)
        return self.actor(h), self.log_std.exp(), self.critic(h).squeeze(-1)


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
        last = delta + gamma * lam * (1 - dones[t]) * last
        adv[t] = last
    return adv, adv + values[:T]


def reward_of(base_reward, action, prev_action, mode, progress, w_torque=0.05, w_smooth=0.5):
    """计算这一组要优化的奖励。progress ∈ [0,1] 是训练进度。"""
    if mode == "fast":
        return base_reward
    # stable：课程学习，前 1/3 惩罚权重 0 -> 1，之后保持 1
    scale = min(1.0, progress / 0.33)
    torque_cost = np.mean(action ** 2)                              # 能量/力矩代价
    smooth_cost = np.mean((action - prev_action) ** 2)              # 动作抖动代价
    return base_reward - scale * (w_torque * torque_cost + w_smooth * smooth_cost)


def train(mode, total_steps=150_000, epochs=10, minibatch=256, gamma=0.99, lam=0.95,
          clip_eps=0.2, lr=3e-4, vf_coef=0.5, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    venv = SyncVectorEnv([lambda: gym.make("Hopper-v5") for _ in range(N_ENVS)])
    model = ContinuousActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    obs, _ = venv.reset(seed=0)
    prev_action = np.zeros((N_ENVS, 3), dtype=np.float32)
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
        progress = it / max(1, iters - 1)

        for t in range(ROLLOUT):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                mean, std, value = model(obs_t)
                dist = D.Normal(mean, std)
                action = dist.sample()
                logp = dist.log_prob(action).sum(-1)
            action_np = np.clip(action.numpy(), -1.0, 1.0)   # 动作缩放：超出 [-1,1] 的动作截断
            next_obs, base_r, terminated, truncated, _ = venv.step(action_np)
            done = np.logical_or(terminated, truncated).astype(np.float32)
            for i in range(N_ENVS):
                r = reward_of(float(base_r[i]), action_np[i], prev_action[i], mode, progress)
                ep_rewards[i] += float(base_r[i])
                rew_buf[t, i] = r
            obs_buf[t] = obs; act_buf[t] = action_np; logp_buf[t] = logp.numpy()
            done_buf[t] = done; val_buf[t] = value.numpy()
            prev_action = np.where(done[:, None] > 0, 0.0, action_np)
            for i in np.where(done > 0)[0]:
                recent.append(ep_rewards[i]); ep_rewards[i] = 0.0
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
                loss = policy_loss + vf_coef * value_loss
                opt.zero_grad()
                loss.backward()
                opt.step()

        if (it + 1) % 15 == 0:
            avg = np.mean(recent[-10:]) if len(recent) >= 10 else np.nan
            print(f"    [{mode}] step={steps_done:>7}  最近回合原始得分 = {avg:.1f}")

    # 评估：确定性动作 mean，统计速度、存活、抖动、力矩
    eval_env = gym.make("Hopper-v5")
    stats = {"return": [], "steps": [], "x_vel": [], "jitter": [], "torque_rms": []}
    for ep in range(5):
        o, _ = eval_env.reset(seed=500 + ep)
        done, total, n, vels, acts = False, 0.0, 0, [], []
        while not done:
            with torch.no_grad():
                mean, _, _ = model(torch.tensor(o, dtype=torch.float32)[None])
            a = np.clip(mean.numpy()[0], -1.0, 1.0)
            o, r, te, tr, info = eval_env.step(a)
            total += r; n += 1
            vels.append(info["x_velocity"]); acts.append(a)
            done = te or tr
        acts = np.array(acts)
        stats["return"].append(total)
        stats["steps"].append(n)
        stats["x_vel"].append(float(np.mean(vels)))
        stats["jitter"].append(float(np.mean(np.sum((acts[1:] - acts[:-1]) ** 2, axis=1))))
        stats["torque_rms"].append(float(np.sqrt(np.mean(acts ** 2))))
    return {k: float(np.mean(v)) for k, v in stats.items()}


if __name__ == "__main__":
    print("=== fast：原始奖励 ===")
    fast = train("fast")
    print("=== stable：原始奖励 + 力矩/抖动惩罚 + 课程 ===")
    stable = train("stable")
    print("\n指标对比（5 回合平均）")
    print(f"{'指标':<12}{'fast':>12}{'stable':>12}")
    for k in ["return", "steps", "x_vel", "jitter", "torque_rms"]:
        print(f"{k:<12}{fast[k]:>12.3f}{stable[k]:>12.3f}")
