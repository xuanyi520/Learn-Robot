"""Q2 完整脚本：对比单环境 MuJoCo、SyncVectorEnv 和 MJX 批量吞吐。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python Q2_2.py

本机：RTX 5060 Laptop 8G，MJX 走 CPU 版 jax（编译约 5 秒，不计入吞吐）。
"""

import pathlib
import time
import gymnasium as gym
import mujoco
import mujoco.mjx as mjx
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.vector import SyncVectorEnv


def bench_mujoco_single(n_steps=2000):
    e = gym.make("Hopper-v5")
    e.reset(seed=0)
    rng = np.random.default_rng(0)
    t = time.time()
    for _ in range(n_steps):
        o, r, te, tr, _ = e.step(rng.uniform(-1, 1, 3))
        if te or tr:
            e.reset()
    dt = time.time() - t
    return n_steps / dt, dt


def bench_sync_vector(n_envs=8, n_total=2000):
    ve = SyncVectorEnv([lambda: gym.make("Hopper-v5") for _ in range(n_envs)])
    ve.reset(seed=0)
    rng = np.random.default_rng(0)
    n = 0
    t = time.time()
    while n < n_total:
        o, r, te, tr, _ = ve.step(rng.uniform(-1, 1, (n_envs, 3)))
        n += n_envs
    dt = time.time() - t
    return n / dt, dt


def bench_mjx(batch_size, n_steps=100):
    xml = str(pathlib.Path(gym.__file__).parent / "envs/mujoco/assets/hopper.xml")
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    dx = mjx.put_data(m, d)
    batch = jax.tree.map(lambda x: jnp.broadcast_to(x[None], (batch_size,) + x.shape), dx)
    model = mjx.put_model(m)
    vstep = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))
    batch = vstep(model, batch)                      # 编译 + 预热
    batch.qpos.block_until_ready()
    t = time.time()
    for _ in range(n_steps):
        batch = vstep(model, batch)
    batch.qpos.block_until_ready()
    dt = time.time() - t
    return batch_size * n_steps / dt, dt, batch


print("后端                         吞吐 steps/s    加速比")
single_rate, single_dt = bench_mujoco_single()
print(f"MuJoCo 单环境                   {single_rate:8.0f}       1.00x")
vec_rate, vec_dt = bench_sync_vector()
print(f"SyncVectorEnv 8 并行            {vec_rate:8.0f}       {vec_rate/single_rate:.2f}x")
for n in (64, 256):
    rate, dt, batch = bench_mjx(n, n_steps=100 if n == 64 else 20)
    print(f"MJX 批量 {n:<4}                   {rate:8.0f}       {rate/single_rate:.2f}x")
    print(f"    最后一批 qpos shape = {batch.qpos.shape}，平均高度 = {float(batch.qpos[:, 1].mean()):.4f}")
