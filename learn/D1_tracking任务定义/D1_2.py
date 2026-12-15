"""D1 完整脚本：搭一个 Hopper 正弦步态跟踪任务，定义观测、窗口、相位、奖励。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python D1_2.py
"""

from collections import deque
import gymnasium as gym
import numpy as np

PERIOD = 100                       # 一个步态周期 100 个控制步
WINDOW = 4                         # 观测窗口：最近 4 帧
AMP = np.array([0.4, 0.6, 0.3])
PHASE_OFF = np.array([0.0, np.pi, np.pi / 2])
TRACK_WEIGHT = 2.0                 # 跟踪项奖励权重
K_TRACK = 2.0                      # 跟踪误差核的陡度


class TrackingHopper(gym.Wrapper):
    """把 Hopper-v5 包成跟踪正弦参考关节角的任务。"""

    def __init__(self, period=PERIOD, window=WINDOW):
        super().__init__(gym.make("Hopper-v5"))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(16 * window,), dtype=np.float32)
        self.period = period
        self.window = window
        self.frames = deque(maxlen=window)
        self.t = 0
        self.ctrl_dt = self.unwrapped.dt * self.unwrapped.frame_skip

    def _ref(self, t):
        p = (t % self.period) / self.period
        q_ref = AMP * np.sin(2 * np.pi * p + PHASE_OFF)
        # 参考角速度：对 q_ref 求导 d/dt = A·ω·cos(ωt+φ)，ω = 2π/(period·ctrl_dt)
        omega = 2 * np.pi / (self.period * self.ctrl_dt)
        qd_ref = AMP * omega * np.cos(2 * np.pi * p + PHASE_OFF)
        phase = np.array([np.sin(2 * np.pi * p), np.cos(2 * np.pi * p)])
        return q_ref, qd_ref, phase

    def _build_obs(self, raw_obs, t):
        q = self.unwrapped.data.qpos[3:6]          # thigh, leg, foot 三个关节角
        q_ref, _, phase = self._ref(t)
        base = np.concatenate([raw_obs.astype(np.float32), (q - q_ref).astype(np.float32), phase])
        # 窗口：把最近 window 帧拼起来
        while len(self.frames) < self.window:
            self.frames.append(base.copy())
        self.frames.append(base.copy())
        return np.concatenate(list(self.frames)).astype(np.float32), q_ref

    def reset(self, **kwargs):
        raw_obs, info = self.env.reset(**kwargs)
        self.t = 0
        self.frames.clear()
        obs, q_ref = self._build_obs(raw_obs, self.t)
        info["q_ref"] = q_ref
        return obs, info

    def step(self, action):
        raw_obs, base_reward, terminated, truncated, info = self.env.step(action)
        self.t += 1
        obs, q_ref = self._build_obs(raw_obs, self.t)
        q = self.unwrapped.data.qpos[3:6]
        err = q - q_ref
        track = float(np.exp(-K_TRACK * np.mean(err ** 2)))
        reward = 1.0 + TRACK_WEIGHT * track         # 活着 +1，跟踪项 [0, 2]
        info["q_ref"] = q_ref
        info["track"] = track
        info["err_abs"] = float(np.mean(np.abs(err)))
        return obs, reward, terminated, truncated, info


def run(policy, seed=0, max_steps=300):
    env = TrackingHopper()
    obs, info = env.reset(seed=seed)
    total, t = 0.0, 0
    while True:
        action = policy(env)
        obs, r, terminated, truncated, info = env.step(action)
        total += r
        t += 1
        if terminated or truncated or t >= max_steps:
            break
    env.close()
    return t, total, info["err_abs"], info["track"]


env = TrackingHopper()
obs, info = env.reset(seed=0)
print("单帧基础观测 = 11（原始）+ 3（关节误差）+ 2（相位）= 16 维")
print("窗口 =", WINDOW, "帧 -> 送入网络的 obs.shape =", obs.shape)
print("控制步长 ctrl_dt =", env.ctrl_dt, "秒；一个周期 =", PERIOD, "步 =", PERIOD * env.ctrl_dt, "秒")
print("t=0 的参考关节角 =", np.round(info["q_ref"], 4))
env.close()

# 三种策略对比：零力矩、随机、简单 PD
def zero_policy(env):
    return np.zeros(3, dtype=np.float32)

rng = np.random.default_rng(0)
def random_policy(env):
    return rng.uniform(-1, 1, 3).astype(np.float32)

def pd_policy(env):
    q = env.unwrapped.data.qpos[3:6]
    qd = env.unwrapped.data.qvel[3:6]
    q_ref, qd_ref, _ = env._ref(env.t)
    return np.clip(5.0 * (q_ref - q) + 0.2 * (qd_ref - qd), -1, 1).astype(np.float32)

print("\n策略            存活步数   累计奖励   末步 |q-q_ref|   末步 track")
for name, pol in [("零力矩", zero_policy), ("随机动作", random_policy), ("简单 PD", pd_policy)]:
    steps, total, err, track = run(pol, seed=0)
    print(f"{name:<10}    {steps:>5}    {total:>8.2f}        {err:.4f}          {track:.4f}")
