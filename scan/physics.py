from __future__ import annotations

import numpy as np

PHASE_CONSTANT = 1.27
MATTER_CONSTANT = 1.52e-4
DM21 = 5.0e-5
ABS_DM31 = 3.0e-3
SIN2_2TH12 = 0.8
SIN_2TH12 = np.sqrt(SIN2_2TH12)
THETA12 = 0.5 * np.arcsin(SIN_2TH12)
ALPHA = DM21 / ABS_DM31
DEFAULT_Q_MAX = 0.1

TABLE_IV = {
    "0-800": 1.284400,
    900: 1.320264,
    1000: 1.356722,
    1100: 1.374506,
    1200: 1.474359,
    1300: 1.516450,
    1400: 1.543904,
    1500: 1.563676,
    1600: 1.578441,
    1700: 1.590218,
    1800: 1.599484,
    1900: 1.607012,
    2000: 1.613276,
    2100: 1.618752,
    2200: 1.622966,
    2300: 1.626689,
    2400: 1.630101,
    2500: 1.633021,
    2600: 1.635155,
    2700: 1.636799,
    2800: 1.638902,
    2900: 1.640515,
    3000: 1.641341,
    3100: 1.642923,
    3200: 1.643719,
    3300: 1.644499,
    3400: 1.653481,
    3500: 1.659367,
    3600: 1.663974,
    3700: 1.668762,
    3800: 1.672956,
    3900: 1.676851,
    4000: 1.681093,
}


def eta_table(L_km: float) -> float:
    if not np.isfinite(L_km) or L_km <= 0:
        raise ValueError(f"baseline must be positive, got {L_km}")
    if L_km <= 800.0:
        return TABLE_IV["0-800"]
    if L_km < 900.0 or L_km > 4000.0:
        raise ValueError(f"baseline {L_km} km outside declared Table IV interpolation range")
    lower = int(np.floor(L_km / 100.0)) * 100
    upper = int(np.ceil(L_km / 100.0)) * 100
    if lower == upper:
        return TABLE_IV[lower]
    weight = (L_km - lower) / (upper - lower)
    return TABLE_IV[lower] + weight * (TABLE_IV[upper] - TABLE_IV[lower])


def mixing_matrix(theta12: float, theta13: float, theta23: float, delta: float) -> np.ndarray:
    s12, s13, s23 = np.sin([theta12, theta13, theta23])
    c12, c13, c23 = np.cos([theta12, theta13, theta23])
    eid = np.exp(1j * delta)
    emid = np.exp(-1j * delta)
    return np.array(
        [
            [c12 * c13, s12 * c13, s13 * emid],
            [-s12 * c23 - c12 * s23 * s13 * eid, c12 * c23 - s12 * s23 * s13 * eid, s23 * c13],
            [s12 * s23 - c12 * c23 * s13 * eid, -c12 * s23 - s12 * c23 * s13 * eid, c23 * c13],
        ],
        dtype=complex,
    )


def oscillation_phase(L_km: float, E_GeV: float) -> float:
    return PHASE_CONSTANT * ABS_DM31 * L_km / E_GeV


def matter_parameter(eta: float, E_GeV: float) -> float:
    return MATTER_CONSTANT * eta * E_GeV / ABS_DM31


def analytic_fg(L_km: float, E_GeV: float, eta: float) -> tuple[float, float, float, float, float]:
    delta_phase = oscillation_phase(L_km, E_GeV)
    ahat = matter_parameter(eta, E_GeV)
    f = delta_phase * np.sinc((1.0 - ahat) * delta_phase / np.pi)
    fbar = delta_phase * np.sinc((1.0 + ahat) * delta_phase / np.pi)
    g = delta_phase * np.sinc(ahat * delta_phase / np.pi)
    return float(delta_phase), float(ahat), float(f), float(fbar), float(g)


def analytic_pair(
    L_km: float,
    E_GeV: float,
    eta: float,
    q: float,
    delta: float,
    ordering: int,
    theta23: float,
    *,
    theta12: float = THETA12,
    sin_2theta12: float = SIN_2TH12,
    dm21: float = DM21,
    abs_dm31: float = ABS_DM31,
) -> tuple[float, float]:
    if ordering not in (1, -1):
        raise ValueError(f"ordering must be +1 or -1, got {ordering}")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q=sin^2(2theta13) outside [0,1]: {q}")
    delta_phase, _, f, fbar, g = analytic_fg(L_km, E_GeV, eta)
    if abs_dm31 != ABS_DM31 or dm21 != DM21 or theta12 != THETA12 or sin_2theta12 != SIN_2TH12:
        ahat = MATTER_CONSTANT * eta * E_GeV / abs_dm31
        delta_phase = PHASE_CONSTANT * abs_dm31 * L_km / E_GeV
        f = delta_phase * np.sinc((1.0 - ahat) * delta_phase / np.pi)
        fbar = delta_phase * np.sinc((1.0 + ahat) * delta_phase / np.pi)
        g = delta_phase * np.sinc(ahat * delta_phase / np.pi)
        f, fbar, g = float(f), float(fbar), float(g)
    alpha = dm21 / abs_dm31
    x = np.sin(theta23) * np.sqrt(q)
    y = alpha * np.cos(theta23) * sin_2theta12
    cos_delta, sin_delta = np.cos(delta), np.sin(delta)
    cos_phi, sin_phi = np.cos(delta_phase), np.sin(delta_phase)
    c0 = cos_delta * cos_phi
    s0 = sin_delta * sin_phi
    if ordering == 1:
        p_nu = x * x * f * f + 2.0 * x * y * f * g * (c0 - s0) + y * y * g * g
        p_anti = x * x * fbar * fbar + 2.0 * x * y * fbar * g * (c0 + s0) + y * y * g * g
    else:
        p_nu = x * x * fbar * fbar - 2.0 * x * y * fbar * g * (c0 + s0) + y * y * g * g
        p_anti = x * x * f * f - 2.0 * x * y * f * g * (c0 - s0) + y * y * g * g
    return float(p_nu), float(p_anti)


def analytic_bilinear_coefficients(
    L_km: float,
    E_GeV: float,
    eta: float,
    ordering: int,
    theta23: float,
    *,
    theta12: float = THETA12,
    sin_2theta12: float = SIN_2TH12,
    dm21: float = DM21,
    abs_dm31: float = ABS_DM31,
) -> dict:
    delta_phase, _, f, fbar, g = analytic_fg(L_km, E_GeV, eta)
    if abs_dm31 != ABS_DM31 or dm21 != DM21 or theta12 != THETA12 or sin_2theta12 != SIN_2TH12:
        ahat = MATTER_CONSTANT * eta * E_GeV / abs_dm31
        delta_phase = PHASE_CONSTANT * abs_dm31 * L_km / E_GeV
        f = float(delta_phase * np.sinc((1.0 - ahat) * delta_phase / np.pi))
        fbar = float(delta_phase * np.sinc((1.0 + ahat) * delta_phase / np.pi))
        g = float(delta_phase * np.sinc(ahat * delta_phase / np.pi))
    alpha = dm21 / abs_dm31
    y = alpha * np.cos(theta23) * sin_2theta12
    cos_phi, sin_phi = np.cos(delta_phase), np.sin(delta_phase)
    c_term = y * y * g * g
    if ordering == 1:
        row_p = [f * f, 2.0 * y * f * g * cos_phi, -2.0 * y * f * g * sin_phi]
        row_pbar = [fbar * fbar, 2.0 * y * fbar * g * cos_phi, 2.0 * y * fbar * g * sin_phi]
    elif ordering == -1:
        row_p = [fbar * fbar, -2.0 * y * fbar * g * cos_phi, -2.0 * y * fbar * g * sin_phi]
        row_pbar = [f * f, -2.0 * y * f * g * cos_phi, 2.0 * y * f * g * sin_phi]
    else:
        raise ValueError(f"ordering must be +1 or -1, got {ordering}")
    return {
        "matrix": np.array([row_p, row_pbar], dtype=float),
        "constant": float(c_term),
        "f": f,
        "fbar": fbar,
        "g": g,
        "y": float(y),
        "delta_phase": float(delta_phase),
    }


def _exact_one(
    L_km: float,
    E_GeV: float,
    eta: float,
    q: float,
    delta: float,
    ordering: int,
    theta23: float,
    anti: bool,
    theta12: float,
    dm21: float,
    abs_dm31: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < q < 1.0:
        raise ValueError(f"q=sin^2(2theta13) must lie in (0,1), got {q}")
    theta13 = 0.5 * np.arcsin(np.sqrt(q))
    U = mixing_matrix(theta12, theta13, theta23, delta)
    V = U.conj() if anti else U
    mass = V @ np.diag([0.0, dm21, ordering * abs_dm31]) @ V.conj().T
    matter_sign = -1.0 if anti else 1.0
    mass = mass + np.diag([matter_sign * MATTER_CONSTANT * eta * E_GeV, 0.0, 0.0])
    values, vectors = np.linalg.eigh(mass)
    phases = np.exp(-1j * 2.0 * PHASE_CONSTANT * L_km / E_GeV * values)
    S = (vectors * phases) @ vectors.conj().T
    amplitude = S[0, 1]
    return float(abs(amplitude) ** 2), S


def exact_pair(
    L_km: float,
    E_GeV: float,
    eta: float,
    q: float,
    delta: float,
    ordering: int,
    theta23: float,
    *,
    theta12: float = THETA12,
    dm21: float = DM21,
    abs_dm31: float = ABS_DM31,
) -> tuple[float, float]:
    if ordering not in (1, -1):
        raise ValueError(f"ordering must be +1 or -1, got {ordering}")
    p_nu, _ = _exact_one(L_km, E_GeV, eta, q, delta, ordering, theta23, False, theta12, dm21, abs_dm31)
    p_anti, _ = _exact_one(L_km, E_GeV, eta, q, delta, ordering, theta23, True, theta12, dm21, abs_dm31)
    return p_nu, p_anti


def exact_s_matrix(
    L_km: float,
    E_GeV: float,
    eta: float,
    q: float,
    delta: float,
    ordering: int,
    theta23: float,
    *,
    anti: bool = False,
    theta12: float = THETA12,
    dm21: float = DM21,
    abs_dm31: float = ABS_DM31,
) -> np.ndarray:
    _, S = _exact_one(L_km, E_GeV, eta, q, delta, ordering, theta23, anti, theta12, dm21, abs_dm31)
    return S


def theta23_pair(sin2_2theta23: float) -> tuple[float, float]:
    if not 0.0 < sin2_2theta23 <= 1.0:
        raise ValueError(f"sin^2(2theta23) must lie in (0,1], got {sin2_2theta23}")
    lower = 0.5 * np.arcsin(np.sqrt(sin2_2theta23))
    return float(lower), float(np.pi / 2.0 - lower)


def branch_list(sin2_2theta23: float, merge_maximal: bool = True) -> list[tuple[int, str, float]]:
    lower, upper = theta23_pair(sin2_2theta23)
    branches: list[tuple[int, str, float]] = []
    merged = merge_maximal and abs(upper - lower) < 1e-12
    for ordering, ordering_label in ((1, "NO"), (-1, "IO")):
        if merged:
            branches.append((ordering, "maximal", lower))
        else:
            branches.append((ordering, "lower", lower))
            branches.append((ordering, "upper", upper))
    return branches


def canonical_delta(delta: float, tol: float = 1e-11) -> float:
    value = float(delta % (2.0 * np.pi))
    if 2.0 * np.pi - value < tol or value < tol:
        return 0.0
    return value


def angular_distance(delta_a: float, delta_b: float) -> float:
    diff = abs(canonical_delta(delta_a) - canonical_delta(delta_b))
    return float(min(diff, 2.0 * np.pi - diff))
