import numpy as np

L1 = 0.3
L2 = 0.3

#正运动学
def fk(q):
    q1, q2 = q
    return np.array([
        -L1 * np.sin(q1) - L2 * np.sin(q1 + q2),
        -L1 * np.cos(q1) - L2 * np.cos(q1 + q2),
    ])

def jac(q):
    q1, q2 = q
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([
      [-L1 * c1 -L2 * c12, -L2 * c12],
      [L1 * s1 + L2 * s12, L2 * s12], 
    ])

#前面返回的值是dq：每一个关节该转多少弧度，err：末端误差向量
def dls_step(q, target, lam):
   err = target - fk(q)
   J = jac(q)
   return J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(2), err), err

center = np.array([0.0, -0.35])
radius = 0.15
n_steps = 120
q = np.array([0.0, -1.0]) #q1, q2本身表示的就是弧度
errors, path = [], []

for k in range(n_steps):
    theta = 2 * np.pi * k / n_steps
    target = center + radius * np.array([np.cos(theta), np.sin(theta)])
    #每个目标点迭代20次
    for _ in range(20):
        dq, err = dls_step(q, target, lam=0.01)
        #q1_new = q1_old + dq[0]，q2_new = q2_old + dq[1]
        q = dq + q
    p = fk(q)
    #target - p:目标点-实际点，得到末端指向目标的向量
    #np.linalg.norm()：求这个向量的实际长度
    #erros.append：把这个数追加到列表末尾，算误差
    errors.append(np.linalg.norm(target - p))
    #记录120次p的坐标，p是通过正运动学后的位置
    path .append(p)

errors = np.array(errors)
print(f"平均跟踪误差 {errors.mean():.2e} 米")
print(f"最大跟踪误差 {errors.max():.2e} 米")
print(f"实测路径半径 {np.linalg.norm(np.array(path) - center, axis=1).mean():.4f} 米")