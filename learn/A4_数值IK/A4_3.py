import numpy as np

L1 = 0.3
L2 = 0.3

def fk(q):
    q1, q2 = q
    return np.array([
        -L1 * np.sin(q1) - L2 * np.sin(q1 + q2),
        -L1 * np.cos(q1) - L2 * np.cos(q1 + q2),
    ])

def jac(q):
    q1, q2 = q
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1+q2), np.cos(q1+q2)
    return np.array([
        [-L1 * c1 - L2 * c12, -L2 * c12],
        [L1 * s1 + L2 * s12, L2 * s12],
    ])

def dls_step(q, target, lam):
    err = target - fk(q)
    J = jac(q)
    dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(2), err)
    return dq, err

q = np.array([0.3, -0.5])
target = np.array([0.2, -0.4])
dq, err = dls_step(q, target, lam=0.05)

#np.round(x, 4) = 把 x 里每个数四舍五入，保留 4 位小数。第二个参数就是保留几位
print("当前末端 =", np.round(fk(q), 4))
#np.linalg.norm(err) 是向量 err 的长度，乘 1000 是把「米」换成「毫米」
print("误差     =", np.round(err, 4), " 长度", round(np.linalg.norm(err) * 1000, 1), "毫米")
print("关节增量 =", np.round(dq, 4))