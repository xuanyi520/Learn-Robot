import numpy as np
x, w1, b1, w2, b2 = 0.7, 0.5, 0.0, 2.0, 0.0
z1 = w1 * x + b1
h = np.tanh(z1)
y = w2 * h + b2
print(f"z1={z1:.6f}  h={h:.6f}  y={y:.6f}")