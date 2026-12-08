import numpy as np

l1 = 0.3
l2 = 0.3

def fk_hand(q1,q2):
    x = -l1 * np.sin(q1) - l2 * np.sin(q1 + q2)
    z = -l1 * np.cos(q1) - l2 * np.cos(q1 + q2)
    return np.array([x, z])

def jacobin_fd(q1, q2, h=1e-6):
    x0 = fk_hand(q1, q2)
    col1 = (fk_hand(q1+h, q2)-x0) / h
    col2 = (fk_hand(q1, q2+h)-x0) / h
    return np.column_stack([col1, col2])

print(jacobin_fd(0.3, 0.5))