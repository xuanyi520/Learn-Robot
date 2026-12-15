"""P4 完整脚本：同一正弦轨迹，位置模式 vs 力矩模式（带宽/延迟/限幅）的跟踪误差。

运行：
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ai
    python P4_2.py
"""

import numpy as np


def simulate(f_track=1.0, amp=0.2, T=6.0, dt=0.001, m=1.0,
             Kp=400.0, Kd=40.0, u_max=20.0,
             f_ctrl=100.0, delay=0.0, position_local=False):
    """1 kg 质量块跟踪 r(t)=amp·sin(2π f t)。

    position_local=True：本地位置环 1 kHz（driver 内部），delay 是通信延迟；
    否则：力矩模式，host 以 f_ctrl 下发力矩（零阶保持），测量延迟 delay 秒。
    """
    n = int(T / dt)
    x, v = 0.0, 0.0
    xs, vs, us = np.zeros(n), np.zeros(n), np.zeros(n)
    update_every = 1 if position_local else max(1, int(round(1.0 / (f_ctrl * dt))))
    delay_steps = int(round(delay / dt))
    u_hold = 0.0

    for k in range(n):
        t = k * dt
        r = amp * np.sin(2 * np.pi * f_track * t)
        if k % update_every == 0:
            if k == 0:
                xd, vd = 0.0, 0.0
            else:
                idx = max(0, k - 1 - delay_steps)   # 历史状态：xs[idx] 是时刻 (idx+1)*dt 的状态
                xd, vd = xs[idx], vs[idx]
            u_hold = float(np.clip(Kp * (r - xd) - Kd * vd, -u_max, u_max))
        a = u_hold / m
        v += a * dt
        x += v * dt
        xs[k], vs[k], us[k] = x, v, u_hold

    t = np.arange(n) * dt
    r = amp * np.sin(2 * np.pi * f_track * t)
    mask = t > 1.0                         # 去掉前 1 秒瞬态
    rms = float(np.sqrt(np.mean((r[mask] - xs[mask]) ** 2)))
    sat = float(np.mean(np.abs(us[mask]) >= u_max - 1e-9))
    return rms, sat


if __name__ == "__main__":
    print("跟踪轨迹 r(t) = 0.2·sin(2π·1·t)，m=1 kg，仿真 dt=1 ms")
    configs = [
        ("位置模式 本地1kHz Kp2500 Kd100 延迟1ms", dict(position_local=True, delay=0.001, f_ctrl=1000, Kp=2500, Kd=100)),
        ("力矩模式 100Hz 延迟10ms Kp100 Kd20", dict(f_ctrl=100, delay=0.010, Kp=100, Kd=20)),
        ("力矩模式 100Hz 延迟10ms Kp400 Kd40", dict(f_ctrl=100, delay=0.010, Kp=400, Kd=40)),
        ("力矩模式 100Hz 延迟50ms Kp400 Kd40", dict(f_ctrl=100, delay=0.050, Kp=400, Kd=40)),
        ("力矩模式 100Hz 延迟10ms 限幅5N", dict(f_ctrl=100, delay=0.010, Kp=400, Kd=40, u_max=5.0)),
    ]
    print(f"{'模式':<40}{'RMS误差(m)':>12}{'饱和步比例':>12}")
    for name, kw in configs:
        rms, sat = simulate(**kw)
        print(f"{name:<40}{rms:>12.4f}{sat:>12.4f}")
