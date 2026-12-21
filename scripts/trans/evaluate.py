import matplotlib.pyplot as plt
import numpy as np


def cubic_bezier_derivatives(P0, P1, P2, P3, t):
    t = np.asarray(t, dtype=float)
    u = 1.0 - t

    P = (
        (u**3)[:, None] * P0
        + (3.0 * (u**2) * t)[:, None] * P1
        + (3.0 * u * (t**2))[:, None] * P2
        + (t**3)[:, None] * P3
    )
    dP = (
        (3.0 * (u**2))[:, None] * (P1 - P0)
        + (6.0 * u * t)[:, None] * (P2 - P1)
        + (3.0 * (t**2))[:, None] * (P3 - P2)
    )
    ddP = (
        (6.0 * u)[:, None] * (P2 - 2.0 * P1 + P0)
        + (6.0 * t)[:, None] * (P3 - 2.0 * P2 + P1)
    )

    speed = np.hypot(dP[:, 0], dP[:, 1])
    cross = dP[:, 0] * ddP[:, 1] - dP[:, 1] * ddP[:, 0]
    kappa = cross / np.maximum(speed**3, 1e-12)
    return P, dP, speed, kappa


def compute_arc_length(speed, t):
    """台形則による累積弧長 s(t)"""
    s = np.zeros_like(t, dtype=float)
    dt = np.diff(t)
    s[1:] = np.cumsum(0.5 * (speed[:-1] + speed[1:]) * dt)
    return s


def plot_transition_evaluation(pts, R: float, n_samples: int = 400):
    P0, P1, P2, P3 = pts["P0"], pts["P1"], pts["P2"], pts["P3"]
    t = np.linspace(0.0, 1.0, n_samples + 1)

    _, _, speed, kappa = cubic_bezier_derivatives(P0, P1, P2, P3, t)
    s = compute_arc_length(speed, t)

    kappa_norm = R * kappa          # 無次元曲率 (終端 ~ 1.0)
    cd_norm = kappa_norm - t        # 無次元カント不足量 (均衡速度前提)

    fig, axes = plt.subplots(
        3, 1, figsize=(8.5, 6.5), sharex=True,
    )

    # 上段: t (カント比例), R*kappa, Cd~ の比較
    ax_top = axes[0]
    ax_top.plot(s, t, label="t (cant proportional)", linestyle="--", linewidth=1.8)
    #ax_top.plot(s, kappa_norm, label="R * kappa(s) (dimensionless curvature)", linewidth=2.0)
    axes[1].plot(s, kappa, label="kappa(s) (curvature)", linewidth=2.0)
    #ax_top.plot(s, cd_norm, label="Cd~ = R*kappa(s) - t (cant deficiency)", linewidth=2.0)
    ax_top.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_top.set_ylabel("Dimensionless value")
    ax_top.set_title(f"Transition Curve Evaluation (R = {R:g} m, total arc length = {s[-1]:.2f} m)")
    ax_top.grid(True, alpha=0.3)
    ax_top.legend(loc="best")

    # 下段: 弧長あたりの変化率 d(Cd~)/ds（始終端のカクつき検知用）
    ax_bot = axes[2]
    dcd_ds = np.gradient(cd_norm, s)
    ax_bot.plot(s, dcd_ds, color="tab:red", linewidth=1.6, label="d(Cd~)/ds")
    ax_bot.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
    ax_bot.set_xlabel("Arc length from origin s [m]")
    ax_bot.set_ylabel("d(Cd~)/ds [1/m]")
    ax_bot.grid(True, alpha=0.3)
    ax_bot.legend(loc="best")

    plt.tight_layout()
    return fig, (s, t, kappa, cd_norm)


if __name__ == "__main__":
    # 例: solve_rt_bezier_v2 の出力を想定したダミー呼び出し
    from math import cos, radians, sin

    R = 835.0
    theta = radians(7.5)
    pts_sample = {
        "P0": np.array([0.0, 0.0]),
        "P1": np.array((135.4409, 0.0000)),
        "P2": np.array((278.1495, -0.0119)),
        "P3": np.array((413.8261, 36.3426)),
    }
    fig, _ = plot_transition_evaluation(pts_sample, R=R)
    plt.show()
