"""P3 完整脚本：3 连杆平面臂的全身控制 QP——同时满足平衡（质心）与末端任务。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python P3_2.py
"""

import numpy as np
import scipy.sparse as sp
import osqp

L = np.array([0.3, 0.3, 0.2])
q0 = np.array([0.3, -0.5, 0.8])
V_COM_DES = np.array([0.0, 0.0])     # 平衡任务：质心速度保持 0
V_EE_DES = np.array([0.20, 0.10])    # 末端任务：往右上走 0.2 m/s, 0.1 m/s
DQ_LIMIT = 0.5                       # 关节速度限幅 ±0.5 rad/s


def kinematics(q):
    """返回末端位置和质心位置（3 个连杆等质量）。"""
    a1 = q[0]; a2 = q[0] + q[1]; a3 = q[0] + q[1] + q[2]
    p1 = L[0] * np.array([np.cos(a1), np.sin(a1)])
    p2 = p1 + L[1] * np.array([np.cos(a2), np.sin(a2)])
    p3 = p2 + L[2] * np.array([np.cos(a3), np.sin(a3)])
    c1 = 0.5 * p1
    c2 = p1 + 0.5 * (p2 - p1)
    c3 = p2 + 0.5 * (p3 - p2)
    com = (c1 + c2 + c3) / 3.0
    return p3, com


def jacobian(q, eps=1e-6):
    """数值雅可比：末端 2×3 和质心 2×3。"""
    ee0, com0 = kinematics(q)
    J_ee = np.zeros((2, 3)); J_com = np.zeros((2, 3))
    for j in range(3):
        qp = q.copy(); qp[j] += eps
        ee1, com1 = kinematics(qp)
        J_ee[:, j] = (ee1 - ee0) / eps
        J_com[:, j] = (com1 - com0) / eps
    return J_ee, J_com


def solve_qp(J_ee, J_com, w_com=100.0, w_ee=1.0, hard_com=False):
    """min w_com‖J_com dq - v_com‖² + w_ee‖J_ee dq - v_ee‖²，s.t. |dq| ≤ 0.5。"""
    H = w_com * J_com.T @ J_com + w_ee * J_ee.T @ J_ee
    g = -(w_com * J_com.T @ V_COM_DES + w_ee * J_ee.T @ V_EE_DES)
    P = sp.csc_matrix(2.0 * H)
    q_vec = 2.0 * g
    if hard_com:
        # 质心任务写成硬等式约束 J_com dq = v_com，代替大权重
        A = sp.csc_matrix(np.vstack([J_com, np.eye(3)]))
        l = np.concatenate([V_COM_DES, -DQ_LIMIT * np.ones(3)])
        u = np.concatenate([V_COM_DES, DQ_LIMIT * np.ones(3)])
        # 硬约束模式下目标里不再放 com 项
        H2 = w_ee * J_ee.T @ J_ee
        g2 = -(w_ee * J_ee.T @ V_EE_DES)
        P = sp.csc_matrix(2.0 * H2)
        q_vec = 2.0 * g2
    else:
        A = sp.csc_matrix(np.eye(3))
        l = -DQ_LIMIT * np.ones(3)
        u = DQ_LIMIT * np.ones(3)
    prob = osqp.OSQP()
    prob.setup(P=P, q=q_vec, A=A, l=l, u=u, verbose=False, eps_abs=1e-8, eps_rel=1e-8)
    res = prob.solve()
    return res.x


J_ee, J_com = jacobian(q0)
print("J_ee =", np.round(J_ee, 4))
print("J_com =", np.round(J_com, 4))

print("\n三种优先级设置：")
print(f"{'设置':<28}{'dq':<34}{'质心残差':>10}{'末端残差':>10}{'限幅命中':>10}")
cases = [("加权 w_com=1  w_ee=1", 1.0, 1.0, False),
         ("加权 w_com=100 w_ee=1", 100.0, 1.0, False),
         ("硬约束质心 + 末端目标", 0.0, 1.0, True)]
for name, wc, we, hard in cases:
    dq = solve_qp(J_ee, J_com, wc, we, hard)
    r_com = np.linalg.norm(J_com @ dq - V_COM_DES)
    r_ee = np.linalg.norm(J_ee @ dq - V_EE_DES)
    active = int(np.sum(np.isclose(np.abs(dq), DQ_LIMIT, atol=1e-4)))
    print(f"{name:<28}{np.round(dq, 3)}   {r_com:>10.4f}{r_ee:>10.4f}{active:>10}")
