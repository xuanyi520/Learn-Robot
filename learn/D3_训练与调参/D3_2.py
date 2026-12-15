"""D3 完整脚本：用连续 PPO 训 D1/D2 的正弦跟踪任务，带诊断打印。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python D3_2.py

本机实测约 3–5 分钟（500k 步，8 并行环境）。
"""

from collections import deque
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.distributions as D
from gymnasium.vector import SyncVectorEnv

torch.manual_seed(0)
np.random.seed(0)
PERIOD = 100
WINDOW = 4
AMP = np.array([0.4, 0.6, 0.3])
PHASE_OFF = np.array([0.0, np.pi, np.pi / 2])

W = {"track_joint": 2.0, "track_vel": 0.5, "height": 0.5, "alive": 1.0,
     "foot_contact": 0.2, "torque": 0.05, "torque_rate": 0.1, "joint_limit": 0.5}


class TrackingHopper(gym.Wrapper):
    def __init__(self, period=PERIOD, window=WINDOW):
        super().__init__(gym.make("Hopper-v5"))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(16 * window,), dtype=np.float32)
        self.period = period
        self.window = window
        self.frames = deque(maxlen=window)
        self.t = 0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.ctrl_dt = self.unwrapped.dt * self.unwrapped.frame_skip

    def _ref(self, t):
        p = (t % self.period) / self.period
        q_ref = AMP * np.sin(2 * np.pi * p + PHASE_OFF)
        omega = 2 * np.pi / (self.period * self.ctrl_dt)
        qd_ref = AMP * omega * np.cos(2 * np.pi * p + PHASE_OFF)
        phase = np.array([np.sin(2 * np.pi * p), np.cos(2 * np.pi * p)])
        return q_ref, qd_ref, phase

    def _build_obs(self, raw_obs, t):
        q = self.unwrapped.data.qpos[3:6]
        q_ref, _, phase = self._ref(t)
        base = np.concatenate([raw_obs.astype(np.float32), (q - q_ref).astype(np.float32), phase])
        while len(self.frames) < self.window:
            self.frames.append(base.copy())
        self.frames.append(base.copy())
        return np.concatenate(list(self.frames)).astype(np.float32)

    def reset(self, **kwargs):
        raw_obs, info = self.env.reset(**kwargs)
        self.t = 0
        self.frames.clear()
        self.prev_action[:] = 0.0
        return self._build_obs(raw_obs, self.t), info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        raw_obs, _, terminated, truncated, info = self.env.step(action)
        self.t += 1
        q = self.unwrapped.data.qpos[3:6]
        qvel = self.unwrapped.data.qvel[3:6]
        q_ref, qd_ref, _ = self._ref(self.t)
        height = float(self.unwrapped.data.qpos[1])
        foot_z = float(self.unwrapped.data.body("foot").xpos[2])
        e_q = q - q_ref
        e_v = qvel - qd_ref
        terms = {
            "track_joint": float(np.exp(-2.0 * np.mean(e_q ** 2))),
            "track_vel": float(np.exp(-0.5 * np.mean(e_v ** 2))),
            "height": float(np.exp(-5.0 * (height - 1.25) ** 2)),
            "alive": 1.0,
            "foot_contact": 1.0 if foot_z < 0.05 else 0.0,
            "torque": float(-np.mean(action ** 2)),
            "torque_rate": float(-np.mean((action - self.prev_action) ** 2)),
            "joint_limit": float(-np.sum(np.maximum(0.0, np.abs(q) - 1.0) ** 2)),
        }
        self.prev_action = action
        reward = sum(W[k] * terms[k] for k in W)
        info["terms"] = terms
        info["q_ref"] = q_ref
        return self._build_obs(raw_obs, self.t), reward, terminated, truncated, info


class ContinuousActorCritic(nn.Module):
    def __init__(self, obs_dim=64, act_dim=3, hidden=64):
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


def train(total_steps=500_000, n_envs=8, rollout=128, epochs=10, minibatch=256,
          gamma=0.99, lam=0.95, clip_eps=0.2, lr=3e-4, vf_coef=0.5, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    venv = SyncVectorEnv([lambda: TrackingHopper() for _ in range(n_envs)])
    model = ContinuousActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    obs, _ = venv.reset(seed=0)
    ep_rewards = np.zeros(n_envs)
    recent, recent_err = [], []
    steps_done = 0
    iters = total_steps // (n_envs * rollout)

    for it in range(iters):
        obs_buf = np.zeros((rollout, n_envs, 64), dtype=np.float32)
        act_buf = np.zeros((rollout, n_envs, 3), dtype=np.float32)
        logp_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        rew_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        val_buf = np.zeros((rollout, n_envs), dtype=np.float32)

        for t in range(rollout):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                mean, std, value = model(obs_t)
                dist = D.Normal(mean, std)
                action = dist.sample()
                logp = dist.log_prob(action).sum(-1)
            raw_action = action.numpy()                 # 存网络原始采样，用于重算 logp
            action_np = np.clip(raw_action, -1.0, 1.0)  # 送进环境的动作截断到 [-1,1]
            next_obs, reward, terminated, truncated, _ = venv.step(action_np)
            done = np.logical_or(terminated, truncated).astype(np.float32)
            obs_buf[t] = obs; act_buf[t] = raw_action; logp_buf[t] = logp.numpy()
            rew_buf[t] = reward; done_buf[t] = done; val_buf[t] = value.numpy()
            ep_rewards += reward
            for i in np.where(done > 0)[0]:
                recent.append(ep_rewards[i]); ep_rewards[i] = 0
            obs = next_obs
            steps_done += n_envs

        with torch.no_grad():
            _, _, last_v = model(torch.tensor(obs, dtype=torch.float32))
        values_ext = np.concatenate([val_buf, last_v.numpy()[None, :]], axis=0)
        adv, returns = compute_gae(rew_buf, values_ext, done_buf, gamma, lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        b_obs = torch.tensor(obs_buf.reshape(-1, 64), dtype=torch.float32)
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
            avg = float(np.mean(recent[-10:])) if len(recent) >= 10 else float("nan")
            print(f"    step={steps_done:>7}  最近回合总奖励 = {avg:.1f}")

    # 评估 3 回合，统计跟踪误差和存活步数
    eval_env = TrackingHopper()
    stats = {"steps": [], "return": [], "track_joint": [], "track_vel": [], "err_abs": []}
    for ep in range(3):
        obs, _ = eval_env.reset(seed=200 + ep)
        done, total, n, tj, tv, errs = False, 0.0, 0, [], [], []
        while not done and n < 1000:
            with torch.no_grad():
                mean, _, _ = model(torch.tensor(obs, dtype=torch.float32)[None])
            a = np.clip(mean.numpy()[0], -1.0, 1.0)
            obs, r, te, tr, info = eval_env.step(a)
            total += r; n += 1
            tj.append(info["terms"]["track_joint"]); tv.append(info["terms"]["track_vel"])
            q = eval_env.unwrapped.data.qpos[3:6]
            errs.append(np.mean(np.abs(q - info["q_ref"])))
            done = te or tr
        stats["steps"].append(n); stats["return"].append(total)
        stats["track_joint"].append(float(np.mean(tj)))
        stats["track_vel"].append(float(np.mean(tv)))
        stats["err_abs"].append(float(np.mean(errs)))
    eval_env.close()
    return {k: float(np.mean(v)) for k, v in stats.items()}


if __name__ == "__main__":
    print("D3 PPO 训练正弦跟踪任务（500k 步，8 并行环境）")
    result = train()
    print("\n评估 3 回合平均：")
    for k, v in result.items():
        print(f"    {k:<12} = {v:.4f}")
