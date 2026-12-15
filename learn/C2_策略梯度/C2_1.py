"""C2 最小模块：手算一次 log 导数技巧，和数值差分对账。

策略：π(动作=1 | 状态 s) = σ(θ · s)，θ 只有两个参数。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python C2_1.py
"""

import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

s = np.array([1.0, 0.5])        # 假设状态只有两个特征
theta = np.array([-0.2, 0.4])   # 策略参数
a = 1                           # 这次实际采到的动作

z = float(theta @ s)
p = sigmoid(z)
logp = np.log(p if a == 1 else 1 - p)
# 解析梯度：d log π / dθ = (a - p) * s
grad_analytic = (a - p) * s

# 数值差分：扰动每个参数 ±eps，看 logp 变多少
eps = 1e-6
grad_numeric = np.zeros_like(theta)
for i in range(len(theta)):
    tp = theta.copy(); tp[i] += eps
    tm = theta.copy(); tm[i] -= eps
    lp_p = np.log(sigmoid(tp @ s) if a == 1 else 1 - sigmoid(tp @ s))
    lp_m = np.log(sigmoid(tm @ s) if a == 1 else 1 - sigmoid(tm @ s))
    grad_numeric[i] = (lp_p - lp_m) / (2 * eps)

print("z =", z, " p =", round(p, 6), " logp =", round(logp, 6))
print("解析梯度 =", np.round(grad_analytic, 6))
print("数值梯度 =", np.round(grad_numeric, 6))
print("最大差   =", np.max(np.abs(grad_analytic - grad_numeric)))
