import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
#固定numpy的随机源，管的是造数据                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   
rng = np.random.default_rng(0)

x_tr = rng.uniform(-1, 1, (60, 1))
x_va = rng.uniform(-1, 1, (300, 1))
y_tr = np.sin(3 * x_tr) + 0.3*x_tr + rng.normal(0, 0.2, x_tr.shape)
y_va = np.sin(3 * x_va) + 0.3 * x_va + rng.normal(0, 0.2, x_va.shape)

Xtr = torch.tensor(x_tr, dtype=torch.float32); Ytr = torch.tensor(y_tr, dtype=torch.float32)
Xva = torch.tensor(x_va, dtype=torch.float32); Yva = torch.tensor(y_va, dtype=torch.float32)  

model = nn.Sequential(nn.Linear(1, 64), nn.Tanh(),
                      nn.Linear(64, 64), nn.Tanh(),
                      nn.Linear(64, 1))
opt = torch.optim.Adam(model.parameters(), lr = 0.01)
#model(xtr):60个x喂进去,网络一层层算,吐出60个预测值
#mse_loss(...):一个一个核对批改，打总分
#.backward()：问责，每个参数哪里不对，把责任权重给下一步的opt.step(),其实就是算出梯度
#opt.step():每个参数按照自己那份责任挪一步，梯度规则：新参数=老参数-学习率*梯度,其中梯度就是更新后的偏导数
for _ in range(3000):
    opt.zero_grad()
    nn.functional.mse_loss(model(Xtr), Ytr).backward()
    opt.step()

with torch.no_grad():
    tr = nn.functional.mse_loss(model(Xtr), Ytr).item()
    va = nn.functional.mse_loss(model(Xva), Yva).item()
print(f"训练 {tr:.4f}  验证 {va:.4f}  泛化比 {va/tr:.2f}")