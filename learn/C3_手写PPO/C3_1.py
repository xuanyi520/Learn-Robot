"""C3 最小模块：算一次 PPO 的 ratio 和 clip 目标。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C3_1.py
"""

import numpy as np

eps = 0.2                 # 代码里叫 eps，公式里叫 ε
logp_old = np.log([0.5, 0.5])    # 采样时旧策略的两个动作概率
logp_new = np.log([0.8, 0.8])    # 更新后新策略的概率
adv = np.array([1.0, -1.0])      # 两条样本的优势：一好一坏

ratio = np.exp(logp_new - logp_old)
clipped = np.clip(ratio, 1 - eps, 1 + eps)
surr = np.minimum(ratio * adv, clipped * adv)
print("ratio       =", np.round(ratio, 4))
print("clip 后的 r =", np.round(clipped, 4))
print("ratio*adv   =", np.round(ratio * adv, 4))
print("clip*adv    =", np.round(clipped * adv, 4))
print("PPO 目标    =", np.round(surr, 4), " 平均 =", round(float(surr.mean()), 4))
