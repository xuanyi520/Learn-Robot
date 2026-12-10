"""
H6 玩具实验：冻结主干 + 只训一个小头（RLT 机制的玩具复现，非原方法复现）

任务：2D 平面到达。点在 [-1,1]^2 里移动，每步最多走 0.05，目标是走到随机点附近。

对比两条路：
  A 从零 PPO：一个完整 MLP，从随机初始化开始学
  B RL token：先行为克隆（BC）训主干，冻结主干，只训 token 层 + 残差头

跑法：python rlt_toy.py（ai 环境，CPU，约 15 秒）
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
np.random.seed(0)
GAMMA = 0.99


# ============ 1. 环境 ============
class ReachEnv:
    """2D 平面到达：状态 = [目标 - 位置, 位置]，动作 = 速度方向（-1..1）"""

    def __init__(self, rng):
        self.rng = rng
        self.reset()

    def reset(self):
        self.pos = self.rng.uniform(-1, 1, size=2)
        self.goal = self.rng.uniform(-1, 1, size=2)
        self.t = 0
        return self._obs()

    def _obs(self):
        return np.concatenate([self.goal - self.pos, self.pos]).astype(np.float32)

    def step(self, a):
        a = np.clip(a, -1, 1)
        self.pos = self.pos + 0.05 * a
        self.t += 1
        d = np.linalg.norm(self.goal - self.pos)
        done = d < 0.05 or self.t >= 100
        r = -d + (10.0 if d < 0.05 else 0.0)
        return self._obs(), r, done, d


def expert_action(obs):
    """专家：朝目标满速走"""
    rel = obs[:2]
    return np.clip(rel / (np.linalg.norm(rel) + 1e-6), -1, 1)


# ============ 2. 专家数据 + 行为克隆 ============
def collect_expert(n_episodes=400, seed=1):
    rng = np.random.default_rng(seed)
    env = ReachEnv(rng)
    S, A = [], []
    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        while not done:
            a = np.clip(expert_action(obs) * 0.9 + rng.normal(0, 0.08, 2), -1, 1)
            S.append(obs)
            A.append(a)
            obs, _, done, _ = env.step(a)
    return np.array(S, dtype=np.float32), np.array(A, dtype=np.float32)


class Trunk(nn.Module):
    """VLA 主干的最小替身：两层 MLP，用 BC 训，输出动作"""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 64)
        self.fc2 = nn.Linear(64, 64)
        self.out = nn.Linear(64, 2)

    def features(self, x):
        return F.relu(self.fc2(F.relu(self.fc1(x))))

    def forward(self, x):
        return self.out(self.features(x))


def train_bc(trunk, S, A, epochs=8):
    S, A = torch.tensor(S), torch.tensor(A)
    opt = torch.optim.Adam(trunk.parameters(), lr=1e-3)
    loss = torch.tensor(0.0)
    for _ in range(epochs):
        idx = torch.randperm(len(S))
        for i in range(0, len(S), 512):
            b = idx[i:i + 512]
            loss = F.mse_loss(trunk(S[b]), A[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return loss.item()


# ============ 3. 两种策略 ============
class MLPPolicy(nn.Module):
    """A 组：从零训的完整 MLP"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 2),
        )
        self.log_std = nn.Parameter(torch.full((2,), -1.0))

    def forward(self, x):
        mu = self.net(x)
        return mu, self.log_std.exp().expand_as(mu)


class RLTokenPolicy(nn.Module):
    """B 组：冻结主干，主干输出当基线，只训 token 层 + 残差头"""

    def __init__(self, trunk):
        super().__init__()
        self.trunk = trunk
        for p in self.trunk.parameters():
            p.requires_grad = False
        self.token = nn.Linear(64, 32)      # RL token：把 64 维特征压成 32 维
        self.residual = nn.Linear(32, 2)    # 小头：只学对专家动作的修正
        nn.init.zeros_(self.residual.weight)  # 初始修正为 0，策略从专家水平起步
        nn.init.zeros_(self.residual.bias)
        self.log_std = nn.Parameter(torch.full((2,), -1.0))

    def forward(self, x):
        with torch.no_grad():
            h = self.trunk.features(x)
            base = self.trunk.out(h)        # 冻结主干的输出，不给梯度
        tok = torch.tanh(self.token(h))
        mu = base + self.residual(tok)
        return mu, self.log_std.exp().expand_as(mu)


# ============ 4. 简化 PPO ============
def collect(policy, env, n_episodes=16):
    O, A, L, R = [], [], [], []
    ep_lens = []
    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        n = 0
        while not done:
            o = torch.tensor(obs)
            with torch.no_grad():
                mu, std = policy(o)
                dist = torch.distributions.Normal(mu, std)
                a = dist.sample()
                lp = dist.log_prob(a).sum()
            obs, r, done, _ = env.step(a.numpy())
            O.append(o)
            A.append(a)
            L.append(lp)
            R.append(r)
            n += 1
        ep_lens.append(n)

    O = torch.stack(O)
    A = torch.stack(A)
    L = torch.stack(L)
    R = torch.tensor(R, dtype=torch.float32)

    # 按 episode 算折扣回报，再用全局均值做基线
    rets = torch.zeros_like(R)
    i = 0
    for n in ep_lens:
        G = 0.0
        for t in reversed(range(i, i + n)):
            G = R[t] + GAMMA * G
            rets[t] = G
        i += n
    adv = rets - rets.mean()
    adv = adv / (adv.std() + 1e-8)
    return O, A, L, adv


def update(policy, opt, O, A, L, adv, epochs=4):
    for _ in range(epochs):
        mu, std = policy(O)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(A).sum(-1)
        ratio = (logp - L).exp()
        surr = torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
        loss = -surr.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


# ============ 5. 评估与训练 ============
def act_deterministic(policy, o):
    """确定性动作：策略返回 (mu, std) 就取 mu；主干直接返回动作就用动作"""
    with torch.no_grad():
        out = policy(o)
    mu = out[0] if isinstance(out, tuple) else out
    return mu.numpy()


def evaluate(policy, n=50, seed=999):
    rng = np.random.default_rng(seed)
    env = ReachEnv(rng)
    succ, rets = 0, []
    for _ in range(n):
        obs = env.reset()
        done = False
        ret = 0.0
        d = 9.9
        while not done:
            obs, r, done, d = env.step(act_deterministic(policy, torch.tensor(obs)))
            ret += r
        succ += int(d < 0.05)
        rets.append(ret)
    return succ / n, float(np.mean(rets))


def train(name, policy, rounds=40, lr=3e-3):
    rng = np.random.default_rng(42)
    env = ReachEnv(rng)
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    print(f"  [{name}] 训练参数 {sum(p.numel() for p in params)} 个")
    for r in range(rounds):
        O, A, L, adv = collect(policy, env)
        update(policy, opt, O, A, L, adv)
        if (r + 1) % 10 == 0:
            sr, mr = evaluate(policy)
            print(f"  [{name}] 第 {r+1:2d} 轮: 成功率 {sr:4.0%}  平均回报 {mr:6.1f}")


def main():
    print("1) 生成专家数据并做行为克隆 ...")
    S, A = collect_expert()
    trunk = Trunk()
    loss = train_bc(trunk, S, A)
    print(f"   专家样本 {len(S)} 条，BC 最终 MSE {loss:.4f}")
    sr0, mr0 = evaluate(trunk)
    print(f"   冻结前的 BC 策略: 成功率 {sr0:.0%}  平均回报 {mr0:.1f}\n")

    print("2) A 组：从零 PPO")
    train("从零PPO", MLPPolicy())

    print("\n3) B 组：冻结主干 + RL token")
    trunk2 = Trunk()
    trunk2.load_state_dict(trunk.state_dict())
    train("RLtoken", RLTokenPolicy(trunk2))


if __name__ == "__main__":
    main()