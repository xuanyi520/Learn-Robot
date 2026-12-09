import numpy as np

np.set_printoptions(precision=4, suppress=True)

L1 = 0.3
L2 = 0.3

q1, q2 = np.radians(30), np.radians(20)

def jac(q1, q2):
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([
        [-L1 * c1 -L2 * c12, -L2 * c12],
        [L1 * s1 + L2 * s12, L2 * s12],
    ])

J = jac(q1, q2)
lam = 0.05
err = np.array([0.1, 0.05]) #往右边移动10cm，往上面移动5cm

dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 *np.eye(2), err)
dq0 =  J.T @ np.linalg.solve(J @ J.T, err)
print(f"lam=0.05  的 dq = {dq}")
print(f"lam=0     的 dq = {dq0}")