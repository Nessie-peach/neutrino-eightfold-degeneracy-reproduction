import numpy as np

import bmv_core as core


def resummed_mue_probs(
    L_km,
    E_GeV,
    q13,
    delta,
    theta23,
    ordering,
    eta,
    q12=core.SIN2_2THETA12,
    dm21=core.DM21_EV2,
    dm31_abs=core.DM31_ABS_EV2,
    phase_coeff=core.PHASE_COEFF,
    matter_coeff=core.MATTER_COEFF,
):
    # 定稿规范 05：1-2 子块精确对角化 + 完整 s13 线性耦合（含 O(alpha s13) 项）；
    # J_pm 含 Schr 终态相位 exp(-i lambda_pm T)（T=2 Delta）。
    if ordering not in (1, -1):
        raise ValueError("ordering must be +1 (normal) or -1 (inverted)")
    if not (0.0 < q13 < 1.0):
        raise ValueError("sin^2(2 theta13) must lie in (0, 1)")
    if not (0.0 < q12 <= 1.0):
        raise ValueError("sin^2(2 theta12) must lie in (0, 1]")
    L, E, eta_arr, delta_arr = np.broadcast_arrays(
        np.asarray(L_km, dtype=float),
        np.asarray(E_GeV, dtype=float),
        np.asarray(eta, dtype=float),
        np.asarray(delta, dtype=float),
    )
    if np.any(E <= 0.0) or np.any(L < 0.0):
        raise ValueError("energy must be positive and baseline non-negative")
    theta12 = 0.5 * np.arcsin(np.sqrt(q12))
    s12, c12 = np.sin(theta12), np.cos(theta12)
    c23 = np.cos(theta23)
    s23 = np.sin(theta23)
    theta13 = 0.5 * np.arcsin(np.sqrt(q13))
    s13 = np.sin(theta13)
    alpha = dm21 / dm31_abs
    h = ordering
    Delta = phase_coeff * dm31_abs * L / E
    results = {}
    for anti in (False, True):
        ahat = (matter_coeff * eta_arr * E / dm31_abs) * (-1.0 if anti else 1.0)
        delta_eff = -delta_arr if anti else delta_arr
        b = ahat - alpha * (c12 * c12 - s12 * s12)
        v = alpha * 2.0 * s12 * c12
        dl = np.hypot(b, v)
        safe_dl = np.where(dl > 0.0, dl, 1.0)
        cos2phi = np.where(dl > 0.0, b / safe_dl, 1.0)
        sin2phi = np.where(dl > 0.0, v / safe_dl, 0.0)
        cosphi = np.sqrt(np.maximum(0.0, 0.5 * (1.0 + cos2phi)))
        sinphi = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - cos2phi)))
        lp = 0.5 * (ahat + alpha + dl)
        lm = 0.5 * (ahat + alpha - dl)

        def dyson_integral(lam):
            x = lam - h
            return (
                2.0
                * Delta
                * np.exp(-1j * (lam + h) * Delta)
                * np.sinc(x * Delta / np.pi)
            )

        a0 = (
            -1j
            * c23
            * sin2phi
            * np.exp(-1j * (ahat + alpha) * Delta)
            * np.sin(dl * Delta)
        )
        j_plus = dyson_integral(lp)
        j_minus = dyson_integral(lm)
        h_eff = h - alpha * s12 * s12
        a1 = (
            -1j
            * s23
            * s13
            * np.exp(-1j * delta_eff)
            * (
                h_eff
                * (cosphi * cosphi * j_plus + sinphi * sinphi * j_minus)
                + 0.5
                * v
                * sinphi
                * cosphi
                * (j_minus - j_plus)
            )
        )
        prob = np.abs(a0 + a1) ** 2
        if anti:
            results["P_mue_nubar"] = prob
        else:
            results["P_mue_nu"] = prob
    return results
