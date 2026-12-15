"""D1 最小模块：一条 3 关节正弦参考轨迹长什么样。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python D1_1.py
"""

import numpy as np

PERIOD = 100                       # 100 个控制步一个周期
AMP = np.array([0.4, 0.6, 0.3])    # 三个关节的摆幅（rad）
PHASE_OFF = np.array([0.0, np.pi, np.pi / 2])   # 三个关节之间的相位差

def reference(t):
    p = (t % PERIOD) / PERIOD      # 相位 ∈ [0, 1)
    q_ref = AMP * np.sin(2 * np.pi * p + PHASE_OFF)
    phase = np.array([np.sin(2 * np.pi * p), np.cos(2 * np.pi * p)])
    return q_ref, phase

for t in [0, 25, 50, 75]:
    q_ref, phase = reference(t)
    print(f"t={t:>3}  q_ref={np.round(q_ref, 4)}  phase={np.round(phase, 4)}")
