import numpy as np
import mujoco

np.set_printoptions(precision=4, suppress=True)

L1 = 0.3
L2 = 0.3

XML = """
<mujoco>
    <compiler angle="radian"/>
    <worldbody>
        <body name="link1" pos="0 0 0">
          <joint name="j1" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.02"/>
          <body name="link2" pos="0 0 -0.3">
            <joint name="j2" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.02"/>
            <site name="tip" pos="0 0 -0.3" size="0.01"/>
          </body>
        </body>
    </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")

def fk_hand(q1, q2):
    x = -L1 * np.sin(q1) - L2 * np.sin(q1 + q2)
    z = -L1 * np.cos(q1) - L2 * np.cos(q1 + q2)
    return np.array([x, z])

def jacobian_hand(q1, q2):
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([
        [-L1 * c1 - L2 * c12, -L2 * c12],
        [L1 * s1 + L2 * s12, L2 * s12],
    ])

def jacobian_fd(q1, q2, h=1e-6):
    x0 = fk_hand(q1, q2)
    col1 = (fk_hand(q1 + h, q2) - x0) / h
    col2 = (fk_hand(q1, q2 + h) - x0) / h
    return np.column_stack([col1, col2])

def set_q(q1, q2):
    data.qpos[0] = q1
    data.qpos[1] = q2
    mujoco.mj_forward(model, data)
    return data.site_xpos[tip_id].copy()

q1, q2 = 0.3, 0.5
#用手推的公式
J_hand = jacobian_hand(q1, q2)
#数值差分
J_fd = jacobian_fd(q1, q2)
#mujoco 自带
set_q(q1, q2)
jacp = np.zeros((3, model.nv)) #位置雅可比，3行(x, y, z) * 关节数
jacr = np.zeros((3, model.nv)) #旋转雅可比
mujoco.mj_jacSite(model, data, jacp, jacr, tip_id)
J_mj = jacp[[0, 2], :]

print(f"解析 vs 差分   最大差 {np.abs(J_hand - J_fd).max():.2e}")
print(f"解析 vs MuJoCo 最大差 {np.abs(J_hand - J_mj).max():.2e}")