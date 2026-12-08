import numpy as np

L1 = 0.3
L2 = 0.3

def fk(q):
    q1, q2 = q
    return np.array([
        -L1 * np.sin(q1) - L2 * np.sin(q1 + q2),
        -L1 * np.cos(q1) - L2 * np.cos(q1 + q2),
    ])

print("q = [0.3, -0.5] -> 末端 =", np.round(fk(np.array([0.3, -0.5])), 4))