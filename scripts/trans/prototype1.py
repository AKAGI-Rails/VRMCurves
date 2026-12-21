import numpy as np
from scipy.optimize import least_squares


def cubic_bezier_eval(P0, P1, P2, P3, t):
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

    cross = dP[:, 0] * ddP[:, 1] - dP[:, 1] * ddP[:, 0]
    speed = np.hypot(dP[:, 0], dP[:, 1])
    kappa = cross / np.maximum(speed**3, 1e-12)
    return P, dP, ddP, kappa


def solve_rt_only_bezier(
    R: float,
    theta_deg: float,
    cant_start_deg: float = 0.0,
    cant_end_deg: float = 4.0,
    velocity_mps: float = 22.0,
    gauge_m: float = 1.067,
    gravity: float = 9.80665,
    n_samples: int = 50,
    w_end: float = 20.0,
    alpha_deriv: float = 0.05,
    beta_kappa_end: float = 500.0,
    gamma_length: float = 0.01,
):
    theta = np.deg2rad(theta_deg)
    c0 = np.deg2rad(cant_start_deg)
    c1 = np.deg2rad(cant_end_deg)

    P0 = np.array([0.0, 0.0], dtype=float)
    t_grid = np.linspace(0.0, 1.0, n_samples + 1)
    c_linear = (1.0 - t_grid) * c0 + t_grid * c1
    eq_gain = (gauge_m * (velocity_mps**2)) / gravity

    weights = np.ones_like(t_grid)
    weights[0] = w_end
    weights[-1] = w_end

    # R, theta から初期スケールを推定（あくまで初期値・目安）
    s_ref = max(R * theta, 1.0)
    dir_end = np.array([np.cos(theta), np.sin(theta)])

    x0 = np.array([s_ref / 3.0, s_ref / 3.0, s_ref * np.cos(theta / 2.0), s_ref * np.sin(theta / 2.0)])
    lb = np.array([1e-2 * s_ref, 1e-2 * s_ref, 1e-2 * s_ref, -0.5 * s_ref])
    ub = np.array([3.0 * s_ref, 3.0 * s_ref, 3.0 * s_ref, 3.0 * s_ref])

    def residuals(z):
        L1, L2, X, Y = z
        P3 = np.array([X, Y], dtype=float)
        P1 = P0 + np.array([L1, 0.0])
        P2 = P3 - L2 * dir_end

        P, _, _, kappa = cubic_bezier_eval(P0, P1, P2, P3, t_grid)
        cd = eq_gain * kappa - c_linear

        r_cd = np.sqrt(weights) * cd

        dt = 1.0 / n_samples
        r_deriv = np.sqrt(alpha_deriv) * np.array([
            (cd[1] - cd[0]) / dt,
            (cd[-1] - cd[-2]) / dt,
        ])

        r_kappa_end = np.array([np.sqrt(beta_kappa_end) * (kappa[-1] - 1.0 / R)])

        # 弦長が極端に縮む/伸びるのを抑える弱い正則化
        chord = np.linalg.norm(P3 - P0)
        r_len = np.array([np.sqrt(gamma_length) * ((chord - s_ref) / s_ref)])

        return np.concatenate([r_cd, r_deriv, r_kappa_end, r_len])

    res = least_squares(residuals, x0=x0, bounds=(lb, ub), method="trf")
    L1, L2, X, Y = res.x
    P3 = np.array([X, Y], dtype=float)
    P1 = P0 + np.array([L1, 0.0])
    P2 = P3 - L2 * dir_end

    return {"P0": P0, "P1": P1, "P2": P2, "P3": P3}, res


if __name__ == "__main__":
    pts, sol = solve_rt_only_bezier(R=801.0, theta_deg=15.0)
    print(f"success={sol.success}, cost={sol.cost:.6e}, message={sol.message}")
    for k, v in pts.items():
        print(f"{k}: ({v[0]:.4f}, {v[1]:.4f})")
