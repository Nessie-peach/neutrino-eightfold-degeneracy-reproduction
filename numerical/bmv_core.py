import numpy as np

PHASE_COEFF = 1.27
MATTER_COEFF = 1.52e-4
DM21_EV2 = 5.0e-5
DM31_ABS_EV2 = 3.0e-3
SIN2_2THETA12 = 0.8

# Table IV of Barger, Marfatia, Whisnant (hep-ph/0112119), PDF page 28.
# Values are used with A = MATTER_COEFF * eta * E_GeV (Eq. (3)).
TABLE_IV_BASELINES_KM = np.array(
    [800.0, 900.0, 1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0,
     1600.0, 1700.0, 1800.0, 1900.0, 2000.0, 2100.0, 2200.0, 2300.0,
     2400.0, 2500.0, 2600.0, 2700.0, 2800.0, 2900.0, 3000.0, 3100.0,
     3200.0, 3300.0, 3400.0, 3500.0, 3600.0, 3700.0, 3800.0, 3900.0,
     4000.0],
    dtype=float,
)
TABLE_IV_ETA = np.array(
    [1.284400, 1.320264, 1.356722, 1.374506, 1.474359, 1.516450, 1.543904,
     1.563676, 1.578441, 1.590218, 1.599484, 1.607012, 1.613276, 1.618752,
     1.622966, 1.626689, 1.630101, 1.633021, 1.635155, 1.636799, 1.638902,
     1.640515, 1.641341, 1.642923, 1.643719, 1.644499, 1.653481, 1.659367,
     1.663974, 1.668762, 1.672956, 1.676851, 1.681093],
    dtype=float,
)
TABLE_IV_LOW_BASELINE_ETA = 1.284400


def theta13_from_sin2_2theta13(q13):
    q = np.asarray(q13, dtype=float)
    if np.any((q <= 0.0) | (q >= 1.0)):
        raise ValueError("sin^2(2 theta13) must lie in (0, 1)")
    return 0.5 * np.arcsin(np.sqrt(q))


def theta12_from_sin2_2theta12(q12=SIN2_2THETA12):
    q = float(q12)
    if not (0.0 < q <= 1.0):
        raise ValueError("sin^2(2 theta12) must lie in (0, 1]")
    return 0.5 * float(np.arcsin(np.sqrt(q)))


def theta23_from_sin2_2theta23(q23, octant="lower"):
    q = float(q23)
    if not (0.0 < q <= 1.0):
        raise ValueError("sin^2(2 theta23) must lie in (0, 1]")
    base = 0.5 * float(np.arcsin(np.sqrt(q)))
    if octant == "lower":
        return base
    if octant == "upper":
        return 0.5 * np.pi - base
    raise ValueError("octant must be 'lower' or 'upper'")


def pmns_matrix(theta12, theta13, theta23, delta):
    s12, s13, s23 = np.sin(theta12), np.sin(theta13), np.sin(theta23)
    c12, c13, c23 = np.cos(theta12), np.cos(theta13), np.cos(theta23)
    eid = np.exp(1j * delta)
    emid = np.exp(-1j * delta)
    return np.array(
        [
            [c13 * c12, c13 * s12, s13 * emid],
            [-c23 * s12 - s13 * s23 * c12 * eid,
             c23 * c12 - s13 * s23 * s12 * eid,
             c13 * s23],
            [s23 * s12 - s13 * c23 * c12 * eid,
             -s23 * c12 - s13 * c23 * s12 * eid,
             c13 * c23],
        ],
        dtype=complex,
    )


def eta_from_table_iv(L_km):
    L = np.asarray(L_km, dtype=float)
    if np.any(L < 0.0):
        raise ValueError("baseline must be non-negative")
    if np.any(L > TABLE_IV_BASELINES_KM[-1]):
        raise ValueError("Table IV interpolation is defined only for L <= 4000 km")
    return np.interp(
        L,
        TABLE_IV_BASELINES_KM,
        TABLE_IV_ETA,
        left=TABLE_IV_LOW_BASELINE_ETA,
        right=TABLE_IV_ETA[-1],
    )


def analytic_mue_probs(
    L_km,
    E_GeV,
    q13,
    delta,
    theta23,
    ordering,
    eta,
    q12=SIN2_2THETA12,
    dm21=DM21_EV2,
    dm31_abs=DM31_ABS_EV2,
    phase_coeff=PHASE_COEFF,
    matter_coeff=MATTER_COEFF,
):
    # Eqs. (9)-(16) of hep-ph/0112119, written with np.sinc at the removable
    # A_hat -> 1, 0 singularities.
    if ordering not in (1, -1):
        raise ValueError("ordering must be +1 (normal) or -1 (inverted)")
    L = np.asarray(L_km, dtype=float)
    E = np.asarray(E_GeV, dtype=float)
    eta_arr = np.asarray(eta, dtype=float)
    delta_arr = np.asarray(delta, dtype=float)
    if np.any(E <= 0.0) or np.any(L < 0.0):
        raise ValueError("energy must be positive and baseline non-negative")
    alpha = dm21 / dm31_abs
    a_hat = abs(matter_coeff) * eta_arr * E / dm31_abs
    phase = phase_coeff * dm31_abs * L / E
    f = phase * np.sinc((1.0 - a_hat) * phase / np.pi)
    fb = phase * np.sinc((1.0 + a_hat) * phase / np.pi)
    g = phase * np.sinc(a_hat * phase / np.pi)
    x = np.sin(theta23) * np.sqrt(q13)
    y = alpha * np.cos(theta23) * np.sqrt(q12)
    cos_delta_plus_phase = np.cos(delta_arr + phase)
    cos_delta_minus_phase = np.cos(delta_arr - phase)
    if ordering == 1:
        p_nu = x * x * f * f + 2.0 * x * y * f * g * cos_delta_plus_phase + y * y * g * g
        p_nubar = x * x * fb * fb + 2.0 * x * y * fb * g * cos_delta_minus_phase + y * y * g * g
    else:
        p_nu = x * x * fb * fb - 2.0 * x * y * fb * g * cos_delta_minus_phase + y * y * g * g
        p_nubar = x * x * f * f - 2.0 * x * y * f * g * cos_delta_plus_phase + y * y * g * g
    return {"P_mue_nu": p_nu, "P_mue_nubar": p_nubar}


def hamiltonian_mass2(
    theta12,
    theta13,
    theta23,
    delta,
    ordering,
    eta,
    E_GeV,
    anti=False,
    dm21=DM21_EV2,
    dm31_abs=DM31_ABS_EV2,
    matter_coeff=MATTER_COEFF,
):
    if ordering not in (1, -1):
        raise ValueError("ordering must be +1 (normal) or -1 (inverted)")
    U = pmns_matrix(theta12, theta13, theta23, delta)
    V = U.conj() if anti else U
    H = V @ np.diag([0.0, dm21, ordering * dm31_abs]) @ V.conj().T
    H[0, 0] += matter_coeff * eta * E_GeV * (-1.0 if anti else 1.0)
    return H


def exact_probs_over_grid(
    L_km,
    E_GeV,
    theta12,
    theta13,
    theta23,
    delta,
    ordering,
    eta,
    anti=False,
    dm21=DM21_EV2,
    dm31_abs=DM31_ABS_EV2,
    phase_coeff=PHASE_COEFF,
    matter_coeff=MATTER_COEFF,
):
    if ordering not in (1, -1):
        raise ValueError("ordering must be +1 (normal) or -1 (inverted)")
    L_b, E_b, eta_b = np.broadcast_arrays(
        np.asarray(L_km, dtype=float),
        np.asarray(E_GeV, dtype=float),
        np.asarray(eta, dtype=float),
    )
    if np.any(E_b <= 0.0) or np.any(L_b < 0.0):
        raise ValueError("energy must be positive and baseline non-negative")
    shape = L_b.shape
    U = pmns_matrix(theta12, theta13, theta23, delta)
    V = U.conj() if anti else U
    M0 = V @ np.diag([0.0, dm21, ordering * dm31_abs]) @ V.conj().T
    A = matter_coeff * eta_b * E_b * (-1.0 if anti else 1.0)
    H = np.broadcast_to(M0, shape + (3, 3)).copy()
    H[..., 0, 0] += A
    vals, W = np.linalg.eigh(H)
    prop_phase = np.exp(-1j * 2.0 * phase_coeff * (L_b / E_b)[..., None] * vals)
    S = (W * prop_phase[..., None, :]) @ np.swapaxes(W.conj(), -1, -2)
    probs = np.abs(S) ** 2
    return probs, S


def exact_probability_matrix(
    L_km,
    E_GeV,
    theta12,
    theta13,
    theta23,
    delta,
    ordering,
    eta,
    anti=False,
    dm21=DM21_EV2,
    dm31_abs=DM31_ABS_EV2,
    phase_coeff=PHASE_COEFF,
    matter_coeff=MATTER_COEFF,
):
    probs, S = exact_probs_over_grid(
        L_km,
        E_GeV,
        theta12,
        theta13,
        theta23,
        delta,
        ordering,
        eta,
        anti=anti,
        dm21=dm21,
        dm31_abs=dm31_abs,
        phase_coeff=phase_coeff,
        matter_coeff=matter_coeff,
    )
    return probs, S


def layered_probability_matrix(
    layer_lengths_km,
    layer_etas,
    E_GeV,
    theta12,
    theta13,
    theta23,
    delta,
    ordering,
    anti=False,
    dm21=DM21_EV2,
    dm31_abs=DM31_ABS_EV2,
    phase_coeff=PHASE_COEFF,
    matter_coeff=MATTER_COEFF,
):
    # Piecewise-constant density layers ordered from source to detector.
    if ordering not in (1, -1):
        raise ValueError("ordering must be +1 (normal) or -1 (inverted)")
    lengths = np.asarray(layer_lengths_km, dtype=float)
    etas = np.asarray(layer_etas, dtype=float)
    if lengths.ndim != 1 or lengths.shape != etas.shape:
        raise ValueError("layer_lengths_km and layer_etas must be 1D arrays of equal length")
    if np.any(lengths < 0.0) or E_GeV <= 0.0:
        raise ValueError("layer lengths must be non-negative and energy positive")
    U = pmns_matrix(theta12, theta13, theta23, delta)
    V = U.conj() if anti else U
    M0 = V @ np.diag([0.0, dm21, ordering * dm31_abs]) @ V.conj().T
    S = np.eye(3, dtype=complex)
    for length, eta in zip(lengths, etas):
        if length == 0.0:
            continue
        H = M0.copy()
        H[0, 0] += matter_coeff * eta * E_GeV * (-1.0 if anti else 1.0)
        vals, W = np.linalg.eigh(H)
        layer_phase = np.exp(-1j * 2.0 * phase_coeff * length / E_GeV * vals)
        layer_U = (W * layer_phase) @ W.conj().T
        S = layer_U @ S
    return np.abs(S) ** 2, S
