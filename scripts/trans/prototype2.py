import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt


def cubic_bezier_kappa(P0, P1, P2, P3, t):
    t = np.asarray(t, dtype=float)
    u = 1.0 - t

    dP = (
        (3.0 * (u**2))[:, None] * (P1 - P0)
        + (6.0 * u * t)[:, None] * (P2 - P1)
        + (3.0 * (t**2))[:, None] * (P3 - P2)
    )
    ddP = (
        (6.0 * u)[:, None] * (P2 - 2.0 * P1 + P0)
        + (6.0 * t)[:, None] * (P3 - 2.0 * P2 + P1)
    )

    cross = dP[:, 0] * ddP[:, 1] - dP[:, 1] * ddP[:, 0]
    speed = np.hypot(dP[:, 0], dP[:, 1])
    return cross / np.maximum(speed**3, 1e-12)


def solve_rt_bezier_v2(
    R: float,
    theta_deg: float,
    n_samples: int = 50,
    w_end: float = 10.0,
    alpha_deriv: float = 0.05,
    gamma_length: float = 0.01,
):
    """R と theta_deg のみから、kappa(1) = 1/R を厳密に満たすベジエ制御点を求める"""
    theta = np.deg2rad(theta_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    tan_t = np.tan(theta)
    dir_end = np.array([cos_t, sin_t])

    P0 = np.array([0.0, 0.0], dtype=float)
    t_grid = np.linspace(0.0, 1.0, n_samples + 1)
    dt = 1.0 / n_samples

    weights = np.ones_like(t_grid)
    weights[0] = w_end
    # kappa(1) = 1/R がハード制約なので t=1 の Cd は常に 0

    s_ref = max(R * theta, 1.0)
    x0 = np.array([s_ref / 3.0, s_ref / 3.0, s_ref * np.cos(theta / 2.0)])
    lb = np.array([1e-2 * s_ref, 1e-2 * s_ref, 1e-2 * s_ref])
    ub = np.array([3.0 * s_ref, 3.0 * s_ref, 3.0 * s_ref])

    def build_points(z):
        L1, L2, X = z
        # kappa(1) = 1/R を厳密に満たす Y
        Y = (X - L1) * tan_t - (3.0 * L2**2) / (2.0 * R * cos_t)
        P1 = np.array([L1, 0.0])
        P3 = np.array([X, Y])
        P2 = P3 - L2 * dir_end
        return P0, P1, P2, P3

    def residuals(z):
        pts = build_points(z)
        kappa = cubic_bezier_kappa(*pts, t_grid)

        # 無次元カント不足量 Cd~(t) = R * kappa(t) - t
        cd_norm = R * kappa - t_grid
        r_cd = np.sqrt(weights) * cd_norm

        # 両端の d(Cd~)/dt を 0 に近づけるソフト制約
        r_deriv = np.sqrt(alpha_deriv) * np.array([
            (cd_norm[1] - cd_norm[0]) / dt,
            (cd_norm[-1] - cd_norm[-2]) / dt,
        ])

        # 縮退・引き伸ばし防止の弱い正則化
        chord = np.linalg.norm(pts[3] - pts[0])
        r_len = np.array([np.sqrt(gamma_length) * ((chord - s_ref) / s_ref)])

        return np.concatenate([r_cd, r_deriv, r_len])

    res = least_squares(residuals, x0=x0, bounds=(lb, ub), method="trf")
    P0, P1, P2, P3 = build_points(res.x)
    return {"P0": P0, "P1": P1, "P2": P2, "P3": P3}, res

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
    print("=== test2.py ===")
    R = 495.0
    theta_deg = 15.0
    pts, sol = solve_rt_bezier_v2(R=R, theta_deg=theta_deg,
        n_samples = 50,
        w_end = 10.0,
        alpha_deriv = 0.05,
        gamma_length = 0.01,
    )
    print(f"success={sol.success}, cost={sol.cost:.6e}")
    for k, v in pts.items():
        print(f"{k}: ({v[0]:.4f}, {v[1]:.4f})")

    fig, _ = plot_transition_evaluation(pts, R=R)
    plt.show()