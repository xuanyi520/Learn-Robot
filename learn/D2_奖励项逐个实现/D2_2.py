"""D2 完整脚本：在 D1 的 Hopper 跟踪任务上实现 8 个奖励项并统计各项贡献。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python D2_2.py
"""

from collections import deque
import gymnasium as gym
import numpy as np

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
        obs = self._build_obs(raw_obs, self.t)
        return obs, info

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
        obs = self._build_obs(raw_obs, self.t)
        return obs, reward, terminated, truncated, info


def rollout(policy, seed=0, max_steps=300):
    env = TrackingHopper()
    obs, info = env.reset(seed=seed)
    logs = []
    total = 0.0
    for t in range(max_steps):
        action = policy(env)
        obs, r, terminated, truncated, info = env.step(action)
        logs.append(info["terms"])
        total += r
        if terminated or truncated:
            break
    env.close()
    return logs, total


def zero_policy(env):
    return np.zeros(3)

rng = np.random.default_rng(0)
def random_policy(env):
    return rng.uniform(-1, 1, 3)

def pd_policy(env):
    q = env.unwrapped.data.qpos[3:6]
    qd = env.unwrapped.data.qvel[3:6]
    q_ref, qd_ref, _ = env._ref(env.t)
    return np.clip(5.0 * (q_ref - q) + 0.2 * (qd_ref - qd), -1, 1)


print("零力矩策略 300 步内的 8 项奖励均值")
logs, total = rollout(zero_policy, seed=0)
print(f"{'项':<12}{'term 均值':>12}{'权重':>8}{'加权贡献':>12}")
for k in W:
    mean_term = float(np.mean([x[k] for x in logs]))
    print(f"{k:<12}{mean_term:>12.4f}{W[k]:>8}{W[k]*mean_term:>12.4f}")
print(f"实际累计奖励均值/步 = {total/len(logs):.4f}，步数 = {len(logs)}")

print("\n三项策略的跟踪误差对比（前 200 步或到摔倒）")
print(f"{'策略':<10}{'步数':>6}{'累计奖励':>10}{'track_joint 均值':>16}{'track_vel 均值':>16}")
for name, pol in [("零力矩", zero_policy), ("随机", random_policy), ("PD", pd_policy)]:
    logs, total = rollout(pol, seed=0, max_steps=200)
    tj = np.mean([x["track_joint"] for x in logs])
    tv = np.mean([x["track_vel"] for x in logs])
    print(f"{name:<10}{len(logs):>6}{total:>10.2f}{tj:>16.4f}{tv:>16.4f}")
