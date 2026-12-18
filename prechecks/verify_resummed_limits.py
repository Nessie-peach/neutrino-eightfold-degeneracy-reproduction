from pathlib import Path
import json
import numpy as np

PHASE_CONST = 1.27
MATTER_CONST = 1.52e-4
D21 = 5.0e-5
D31 = 3.0e-3
SIN2_2T12 = 0.8
COS2_T12 = np.sqrt(1.0 - SIN2_2T12)
SIN2_T12 = np.sqrt(SIN2_2T12)
SIN_T12 = np.sqrt(0.5 * (1.0 - COS2_T12))
COS_T12 = np.sqrt(0.5 * (1.0 + COS2_T12))
OUT = Path(__file__).resolve().parent / "resummed_limits_check.json"


def pmns(t12, t13, t23, delta):
    s12, s13, s23 = np.sin([t12, t13, t23])
    c12, c13, c23 = np.cos([t12, t13, t23])
    eid = np.exp(1j * delta)
    emid = np.exp(-1j * delta)
    return np.array([
        [c12 * c13, s12 * c13, s13 * emid],
        [-s12 * c23 - c12 * s23 * s13 * eid, c12 * c23 - s12 * s23 * s13 * eid, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * eid, -c12 * s23 - s12 * c23 * s13 * eid, c23 * c13],
    ], dtype=complex)


def exact_probability(L_km, E_GeV, q13, delta, eta, ordering, theta23, anti=False,
                      dm21=D21):
    t12 = 0.5 * np.arcsin(np.sqrt(SIN2_2T12))
    t13 = 0.5 * np.arcsin(np.sqrt(q13))
    V = pmns(t12, t13, theta23, delta)
    if anti:
        V = V.conj()
    potential = MATTER_CONST * eta * E_GeV * (-1.0 if anti else 1.0)
    M = V @ np.diag([0.0, dm21, ordering * D31]) @ V.conj().T
    M = M + np.diag([potential, 0.0, 0.0])
    values, vectors = np.linalg.eigh(M)
    S = (vectors * np.exp(-1j * 2.0 * PHASE_CONST * L_km / E_GeV * values)) @ vectors.conj().T
    return float(abs(S[0, 1]) ** 2)


def resummed_probability(L_km, E_GeV, q13, delta, eta, ordering, theta23,
                         anti=False, alpha=D21 / D31):
    phase = PHASE_CONST * D31 * L_km / E_GeV
    if phase == 0.0:
        return 0.0
    ahat = MATTER_CONST * eta * E_GeV / D31
    t13 = 0.5 * np.arcsin(np.sqrt(q13))
    s13 = np.sin(t13)
    s23 = np.sin(theta23)
    c23 = np.cos(theta23)
    h = 1.0 if ordering > 0 else -1.0
    a_eff = -ahat if anti else ahat
    delta_eff = -delta if anti else delta
    b = a_eff - alpha * COS2_T12
    c = alpha * SIN2_T12
    dlambda = np.hypot(b, c)
    cos2phi = np.clip(b / dlambda, -1.0, 1.0)
    sin2phi = c / dlambda
    cosp2 = 0.5 * (1.0 + cos2phi)
    sinp2 = 0.5 * (1.0 - cos2phi)
    cosp = np.sqrt(cosp2)
    sinp = np.sqrt(sinp2)
    lam_p = 0.5 * (a_eff + alpha + dlambda)
    lam_m = 0.5 * (a_eff + alpha - dlambda)

    def j_integral(lam):
        cphase = lam - h
        return (
            np.exp(-1j * (lam + h) * phase)
            * 2.0 * phase
            * np.sinc(cphase * phase / np.pi)
        )

    jp = j_integral(lam_p)
    jm = j_integral(lam_m)
    a0 = (
        -1j * c23 * sin2phi
        * np.exp(-1j * (lam_p + lam_m) * phase)
        * np.sin(dlambda * phase)
    )
    linear = (
        (h - alpha * SIN_T12 ** 2) * (cosp2 * jp + sinp2 * jm)
        + 0.5 * c * cosp * sinp * (jm - jp)
    )
    a1 = -1j * s23 * s13 * np.exp(-1j * delta_eff) * linear
    return float(abs(a0 + a1) ** 2)


def check_l_zero():
    worst = 0.0
    for q13 in (0.01, 0.00298):
        for delta in (0.0, 0.7, np.pi):
            for ordering in (1, -1):
                for anti in (False, True):
                    p = resummed_probability(0.0, 2.0, q13, delta, 1.5, ordering,
                                             np.pi / 4.0, anti)
                    worst = max(worst, abs(p))
    assert worst < 1e-15
    return {"max_probability_at_L0": float(worst)}


def check_s13_zero():
    worst = 0.0
    for L_km in (100.0, 1290.0, 4000.0):
        for E_GeV in (0.5, 3.0, 20.0):
            for delta in (0.0, 1.1):
                for ordering in (1, -1):
                    for anti in (False, True):
                        eta = 1.5122409 if L_km == 1290.0 else 1.2844
                        p_res = resummed_probability(
                            L_km, E_GeV, 0.0, delta, eta, ordering,
                            np.pi / 4.0, anti,
                        )
                        p_ex = exact_probability(
                            L_km, E_GeV, 0.0, delta, eta, ordering,
                            np.pi / 4.0, anti,
                        )
                        worst = max(worst, abs(p_res - p_ex))
    assert worst < 1e-12
    return {"max_resummed_vs_exact_abs_diff": float(worst)}


def check_alpha_zero():
    worst = 0.0
    for L_km in (300.0, 1290.0, 4000.0):
        for E_GeV in (1.0, 5.0):
            for delta in (0.0, 0.9):
                for ordering in (1, -1):
                    for anti in (False, True):
                        p_res = resummed_probability(
                            L_km, E_GeV, 0.01, delta, 1.4, ordering,
                            np.pi / 4.0, anti, alpha=0.0,
                        )
                        p_ex = exact_probability(
                            L_km, E_GeV, 0.01, delta, 1.4, ordering,
                            np.pi / 4.0, anti, dm21=0.0,
                        )
                        worst = max(worst, abs(p_res - p_ex))
    assert worst < 5e-4
    return {
        "max_alpha0_resummed_vs_exact_abs_diff": float(worst),
        "note": "residual is O(s13^2) because the resummed formula keeps s13 only to first order",
    }


def check_A_zero():
    worst_exact = 0.0
    worst_solar = 0.0
    for L_km in (300.0, 1290.0, 4000.0):
        for E_GeV in (0.5, 3.0, 20.0):
            for delta in (0.0, 0.9):
                for ordering in (1, -1):
                    for anti in (False, True):
                        p_res = resummed_probability(
                            L_km, E_GeV, 0.01, delta, 0.0, ordering,
                            np.pi / 4.0, anti,
                        )
                        p_ex = exact_probability(
                            L_km, E_GeV, 0.01, delta, 0.0, ordering,
                            np.pi / 4.0, anti,
                        )
                        worst_exact = max(worst_exact, abs(p_res - p_ex))
                        phase = PHASE_CONST * D31 * L_km / E_GeV
                        a_eff = 0.0
                        alpha = D21 / D31
                        b = a_eff - alpha * COS2_T12
                        c = alpha * SIN2_T12
                        dlambda = np.hypot(b, c)
                        sin2phi = c / dlambda
                        p_solar = np.cos(np.pi / 4.0) ** 2 * sin2phi ** 2 * np.sin(dlambda * phase) ** 2
                        a0 = (
                            -1j * np.cos(np.pi / 4.0) * sin2phi
                            * np.exp(-1j * alpha * phase)
                            * np.sin(dlambda * phase)
                        )
                        p_a0 = float(abs(a0) ** 2)
                        worst_solar = max(worst_solar, abs(p_solar - p_a0))
    assert worst_solar < 1e-15
    assert worst_exact < 5e-4
    return {
        "max_solar_term_identity_abs_diff": float(worst_solar),
        "max_full_resummed_vs_exact_vacuum_abs_diff": float(worst_exact),
        "note": "full vs exact vacuum difference is the O(s13^2) remainder, not an identity",
    }


def check_sample_grid():
    energies = np.geomspace(0.5, 20.0, 20)
    baselines = np.geomspace(100.0, 4000.0, 20)
    deltas = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)
    worst = 0.0
    worst_point = None
    for L_km in baselines:
        for E_GeV in energies:
            for delta in deltas:
                for ordering in (1, -1):
                    for anti in (False, True):
                        p_res = resummed_probability(
                            L_km, E_GeV, 0.01, delta, 1.2844, ordering,
                            np.pi / 4.0, anti,
                        )
                        p_ex = exact_probability(
                            L_km, E_GeV, 0.01, delta, 1.2844, ordering,
                            np.pi / 4.0, anti,
                        )
                        diff = abs(p_res - p_ex)
                        if diff > worst:
                            worst = diff
                            worst_point = {
                                "L_km": float(L_km), "E_GeV": float(E_GeV),
                                "delta": float(delta), "ordering": int(ordering),
                                "anti": bool(anti), "resummed": p_res, "exact": p_ex,
                            }
    return {
        "grid": "20x20 geomspace E in [0.5,20] GeV, L in [100,4000] km, eta=1.2844 fixed, q13=0.01, theta23=pi/4, 4 deltas, NO/IO, nu/nubar",
        "entries": 20 * 20 * 4 * 2 * 2,
        "max_abs_difference": float(worst),
        "worst_point": worst_point,
    }


def main():
    result = {
        "scope": "limit and sample-grid validation of finalized 1-2 solar-matter resummed formula (option a)",
        "constants": {
            "phase_const": PHASE_CONST, "matter_const": MATTER_CONST,
            "dm21_eV2": D21, "abs_dm31_eV2": D31,
            "sin2_2theta12": SIN2_2T12,
            "sin2theta12": float(SIN_T12 ** 2), "cos2theta12": float(COS_T12 ** 2),
        },
        "L_to_zero": check_l_zero(),
        "s13_to_zero": check_s13_zero(),
        "alpha_to_zero": check_alpha_zero(),
        "A_to_zero": check_A_zero(),
        "sample_grid": check_sample_grid(),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("L->0 max P:", result["L_to_zero"]["max_probability_at_L0"])
    print("s13->0 diff:", result["s13_to_zero"]["max_resummed_vs_exact_abs_diff"])
    print("alpha->0 diff:", result["alpha_to_zero"]["max_alpha0_resummed_vs_exact_abs_diff"])
    print("A->0 illumination:", result["A_to_zero"])
    print("sample 20x20 max |resummed-exact|:", result["sample_grid"]["max_abs_difference"])
    print("saved:", OUT)


if __name__ == "__main__":
    main()
