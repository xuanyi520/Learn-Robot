"""U0 用 G1 的模型看懂人形。

运行（在仓库根目录）：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python learn/U0_宇树G1模型/U0_1.py
"""

from pathlib import Path

import numpy as np
import mujoco

XML = Path(__file__).resolve().parents[2] / "代码/external/mujoco_menagerie/unitree_g1/g1.xml"

m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)

print("=== 1. 规模 ===")
print(f"nq={m.nq}  nv={m.nv}  nu={m.nu}  njnt={m.njnt}  nbody={m.nbody}")
print(f"qpos[:7] = {np.round(d.qpos[:7], 3)}")

print("\n=== 2. 关节表（前 8 个）===")
for i in range(8):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
    print(f"{i:>2} {name:<24} qpos 地址 {m.jnt_qposadr[i]:>2}  dof 地址 {m.jnt_dofadr[i]:>2}")

print("\n=== 3. 左脚雅可比 ===")
mujoco.mj_forward(m, d)
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
jacp = np.zeros((3, m.nv))
jacr = np.zeros((3, m.nv))
mujoco.mj_jacSite(m, d, jacp, jacr, sid)
print("左脚位置", np.round(d.site_xpos[sid], 4))
print("jacp 形状", jacp.shape, " jacr 形状", jacr.shape)
print("左膝列（dof 9）", np.round(jacp[:, 9], 3))

print("\n=== 4. 和差分对账 ===")
h = 1e-6
fd = np.zeros((3, m.nv))
q0 = d.qpos.copy()
for j in range(m.nv):
    dq = np.zeros(m.nv)
    dq[j] = h
    q1 = q0.copy()
    mujoco.mj_integratePos(m, q1, dq, 1.0)
    d.qpos[:] = q1
    mujoco.mj_forward(m, d)
    p1 = d.site_xpos[sid].copy()
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    fd[:, j] = (p1 - d.site_xpos[sid]) / h
print("解析 vs 差分 最大差 =", np.abs(jacp - fd).max())