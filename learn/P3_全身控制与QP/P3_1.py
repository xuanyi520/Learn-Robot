"""P3 最小模块：用 OSQP 解一个带约束的一次 QP。

    min (x - 1)^2   s.t.  -0.3 <= x <= 0.3

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python P3_1.py
"""

import numpy as np
import scipy.sparse as sp
import osqp

P = sp.csc_matrix(np.array([[2.0]]))      # 0.5·xᵀPx 中的 P（(x-1)^2 = x² -2x +1）
q = np.array([-2.0])
A = sp.csc_matrix(np.array([[1.0]]))
l = np.array([-0.3])                       # 约束下界
u = np.array([0.3])                        # 约束上界

prob = osqp.OSQP()
prob.setup(P=P, q=q, A=A, l=l, u=u, verbose=False, eps_abs=1e-8, eps_rel=1e-8)
res = prob.solve()
print("无约束最优 x = 1.0；带上限 0.3 的解 x =", round(float(res.x[0]), 6))
print("(x-1)^2 =", round(float((res.x[0] - 1) ** 2), 6), "（理论 (0.3-1)^2 = 0.49）")
print("OSQP 返回的 0.5xᵀPx+ qᵀx =", round(float(res.info.obj_val), 6), "（比上面少常数项 1）")
