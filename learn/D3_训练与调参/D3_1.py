"""D3 最小模块：算一组 PPO 诊断指标（clip fraction、近似 KL、解释方差）。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python D3_1.py
"""

import numpy as np

logp_old = np.log([0.5, 0.5, 0.5, 0.5])       # 采样时的 log π_old
logp_new = np.log([0.6, 0.45, 0.55, 0.7])     # 更新后的 log π_new
adv = np.array([1.0, -0.5, 0.2, 0.8])

ratio = np.exp(logp_new - logp_old)
clip_frac = np.mean((ratio < 0.8) | (ratio > 1.2))     # 超出 [1-ε,1+ε] 的比例
approx_kl = np.mean(logp_old - logp_new)               # 近似 KL 的采样估计

returns = np.array([3.0, 2.0, 1.0, 0.0])
values = np.array([2.8, 2.2, 0.9, 0.2])
explained_var = 1 - np.var(returns - values) / np.var(returns)

print("ratio =", np.round(ratio, 4))
print("clip_frac =", round(float(clip_frac), 4))
print("approx_kl =", round(float(approx_kl), 6))
print("explained_var =", round(float(explained_var), 4))
