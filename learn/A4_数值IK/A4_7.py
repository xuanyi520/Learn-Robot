import numpy as np


L1, L2, L3 = 0.3, 0.3, 0.2

def fk3(q):
    q1, q2, q3 = q
    return np.array([
        -L1 * np.sin(q1) - L2 * np.sin(q1 + q2) - L3 * np.sin(q1 + q2 + q3),
        -L1 * np.cos(q1) - L2 * np.cos(q1 + q2) - L3 * np.cos(q1 + q2 + q3),
    ])
def jac3(q):
    q1, q2, q3 = q
    c1, s1 = np.cos(q1), np.sin(q1)
    c12, s12 = np.cos(q1 + q2), np.sin(q1 + q2)
    c123, s123 = np.cos(q1 + q2 + q3), np.sin(q1 + q2 +q3)
    return np.array([
        [-L1 * c1 - L2 * c12 - L3 * c123, -L2 * c12 - L3 * c123, -L3 * c123],
        [L1 * s1 + L2 * s12 + L3 * s123, L2 * s12 + L3 * s123, L3 * s123],
    ])

target = np.array([0.0, -0.55])
q_posture = ([1.0, -1.6, -0.3])

def solve3(q0, use_nullspace):
    q = np.array(q0 , dtype=float)
    for _ in range(600):
        e = target - fk3(q)
        J = jac3(q)
        Jpinv = J.T @ np.linalg.inv(J @ J.T + 0.005 ** 2 * np.eye(2))
        dq = Jpinv @ e                                                    # 主任务
        if use_nullspace:
            dq = dq + (np.eye(3) - Jpinv @ J) @ (-0.5 * (q - q_posture))  # 零空间姿态
        q = q + dq
    return q

for use_ns, name in [(False, "只用末端任务"), (True, "末端 + 零空间")]:
    q = solve3([0.3, -0.5, -0.3], use_ns)
    print(f"{name}: 关节 {np.round(q, 3)}  末端 {np.round(fk3(q), 4)}  "
          f"误差 {np.linalg.norm(target - fk3(q)) * 1000:.3f} 毫米")