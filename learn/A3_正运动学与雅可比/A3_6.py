import numpy as np
import mujoco

np.set_printoptions(precision=4, suppress=True)

L1 = 0.3
L2 = 0.3

def fk_hand(q1, q2):
    x = -L1 * np.sin(q1) - L2 * np.sin(q1 + q2)
    z = -L1 * np.cos(q1) - L2 * np.cos(q1 + q2)
    return np.array([x, z])

def jacobian_hand(q1, q2):
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([
        [-L1 * c1 - L2 * c12, -L2 * c12],
        [L1 * s1 + L2 * s12, L2 * s12]
    ])

q1, q2 = 0.3, 0.5
J = jacobian_hand(q1, q2)
print(f"当前姿态 q1={q1}, q2={q2}")
print(f"雅可比 J:\n{J}\n")

#只让关节1转1°
dq1 = np.radians(1.0)  
#转之前
p0 = fk_hand(q1, q2) 
#转之后
p1 = fk_hand(q1+dq1, q2)
print(f"只转j1一度：末端移动{np.linalg.norm(p1 - p0)*1000:.2f}毫米")
print(f"雅可比预测J[:.0] * dq1 = {J[:, 0] * dq1}米") 
print(f"实际位移               = {p1 - p0}米")

#速度层面法
qd = np.array([1.0, -0.5]) # 关节速度：j1 每秒转 1 弧度，j2 每秒转 -0.5 弧度
v_end = J @ qd
print(f"关节速度{qd} rad/s -> 末端速度 {v_end} m/s")