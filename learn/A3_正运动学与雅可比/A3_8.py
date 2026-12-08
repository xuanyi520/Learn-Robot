import numpy as np

np.set_printoptions(precision=4, suppress=True)

L1 = 0.3
L2 = 0.3

def jacobian_hand(q1, q2):
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([
        [-L1 * c1 - L2 * c12, -L2 * c12],
        [L1 * s1 + L2 * s12,   L2 * s12]
    ])

print("q2(度)    det(J)")
for q2_deg in [90, 60, 30, 10, 1, 0]:
    q2r = np.radians(q2_deg)
    Jn = jacobian_hand(0.0, q2r)
    print(f"{q2_deg:5.0f}   {np.linalg.det(Jn):+.6f}")

print("\n完全伸直(q1 = 0, q2 = 0) 的雅可比: ")
print(jacobian_hand(0.0, 0.0))

print("\n让末端以 0.1 m/s 向上，需要的关节速度:")
for q2_deg in [30, 5, 1, 0.1]:
    q2r = np.radians(q2_deg)
    Jn = jacobian_hand(0.0, q2r)
    v_des = np.array([0.0, 0.1])
    dq = np.linalg.solve(Jn, v_des)
    print(f"q2={q2_deg:5.1f} 度  ->  {np.abs(dq).max():10.2f} rad/s")