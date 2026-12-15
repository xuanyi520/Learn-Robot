"""Q2 最小模块：用 MJX 一次算 64 个 Hopper 的 1 步。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python Q2_1.py
"""

import pathlib
import gymnasium
import mujoco
import mujoco.mjx as mjx
import jax
import jax.numpy as jnp

xml = str(pathlib.Path(gymnasium.__file__).parent / "envs/mujoco/assets/hopper.xml")
m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

dx = mjx.put_data(m, d)
N = 64
batch = jax.tree.map(lambda x: jnp.broadcast_to(x[None], (N,) + x.shape), dx)
vstep = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))   # 编译会花几秒
batch = vstep(mjx.put_model(m), batch)
batch.qpos.block_until_ready()

print("batch qpos shape =", batch.qpos.shape, "（64 个环境 × 6 个自由度）")
print("第 1 个环境的 qpos =", batch.qpos[0])
print("64 个环境第 1 步后的平均 rootz 高度 =", round(float(jnp.mean(batch.qpos[:, 1])), 4))
