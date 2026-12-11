import numpy as np
import mujoco
import mink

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
tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")

#三个核心对象：构型、任务、限位
config = mink.Configuration(model)#新建一个构型对象，关节角默认全0
#config.data.qpos 里面装着关节角;config.data 里面装着测量结果(各点坐标)
config.update(q=np.array([0.0, -1.0]))#把构型设成[0,-1],并重算一遍坐标
mujoco.mj_forward(model, config.data)#前向传播，算出末端、各点在哪里

#选择名字为tip的控制点，类型名为site，输出一个task，由他保管目标在哪里
#orientation_cost=0.0，朝向不管
task = mink.FrameTask("tip", "site", position_cost=1.0, orientation_cost=0.0)
Limits = [mink.ConfigurationLimit(model)]

center = np.array([0.0, -0.35])
radius = 0.15
n_steps = 120
dt = 1e-2
errs = []

for k in range(n_steps):
    theta = 2 * np.pi * k / n_steps
    target = center + radius * np.array([np.cos(theta), np.sin(theta)])
    #mink处理3d，平面任务把y固定为0
    task.set_target(mink.SE3.from_translation(np.array([target[0], 0.0, target[1]])))
    for _ in range(20):
        #每调用一次solve_ik就会让mink看一下现在在哪里，更新config，用算好的task来定目标位置，从而实现err的更新
        velocity = mink.solve_ik(config, [task], dt, solver="daqp",
                                 damping=1e-3, limits=Limits)
        config.integrate_inplace(velocity, dt)
    mujoco.mj_forward(model, config.data)
    p = config.data.site_xpos[tip_id]
    errs.append(np.linalg.norm(np.array([p[0], p[2]]) - target))

errs = np.array(errs)
print(f"平均跟踪误差 {errs.mean():.2e} 米")
print(f"最大跟踪误差 {errs.max():.2e} 米")
print(f"最终关节角 {np.round(config.q, 4)}")