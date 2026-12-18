from pathlib import Path
import json
import numpy as np

PHASE_CONST = 1.27
MATTER_CONST = 1.52e-4
D21 = 5.0e-5
D31 = 3.0e-3
SIN2_2T12 = 0.8
ALPHA = D21 / D31
SIN2T12 = np.sqrt(SIN2_2T12)
OUT = Path(__file__).resolve().parent / "matching_conditions_check.json"


def coefficients(L_km, E_GeV, eta):
    phase = PHASE_CONST * D31 * L_km / E_GeV
    ahat = MATTER_CONST * eta * E_GeV / D31
    f = phase * np.sinc((1.0 - ahat) * phase / np.pi)
    fbar = phase * np.sinc((1.0 + ahat) * phase / np.pi)
    g = phase * np.sinc(ahat * phase / np.pi)
    return phase, ahat, f, fbar, g


def bmv_pair(L_km, E_GeV, q13, delta, eta, ordering, theta23):
    phase, ahat, f, fbar, g = coefficients(L_km, E_GeV, eta)
    x = np.sin(theta23) * np.sqrt(q13)
    y = ALPHA * np.cos(theta23) * SIN2T12
    co, si = np.cos(delta), np.sin(delta)
    cp, sp = np.cos(phase), np.sin(phase)
    if ordering > 0:
        p_nu = x * x * f * f + 2.0 * x * y * f * g * (co * cp - si * sp) + y * y * g * g
        p_nb = x * x * fbar * fbar + 2.0 * x * y * fbar * g * (co * cp + si * sp) + y * y * g * g
    else:
        p_nu = x * x * fbar * fbar - 2.0 * x * y * fbar * g * (co * cp + si * sp) + y * y * g * g
        p_nb = x * x * f * f - 2.0 * x * y * f * g * (co * cp - si * sp) + y * y * g * g
    return np.array([p_nu, p_nb], dtype=float)


def canonical_delta(delta):
    d = float(delta % (2.0 * np.pi))
    if min(d, 2.0 * np.pi - d) < 1e-12:
        return 0.0
    return d


def check_intrinsic():
    L_km = 1290.0
    eta = 1.5122409
    phase = 3.0 * np.pi / 4.0
    E_GeV = PHASE_CONST * D31 * L_km / phase
    theta23 = np.pi / 4.0
    q = 0.01
    delta = 0.0
    _, _, f, fbar, g = coefficients(L_km, E_GeV, eta)
    x = np.sin(theta23) * np.sqrt(q)
    y = ALPHA * np.cos(theta23) * SIN2T12
    denom = f * f + fbar * fbar - 2.0 * f * fbar * np.cos(2.0 * phase)
    xp2 = x * x + 4.0 * y * g * np.sin(2.0 * phase) * (
        y * g * np.sin(2.0 * phase)
        + x * f * np.sin(phase - delta)
        + x * fbar * np.sin(phase + delta)
    ) / denom
    xpc = x * np.cos(delta) + (f + fbar) * (x * x - xp2) / (4.0 * y * g * np.cos(phase))
    xps = x * np.sin(delta) - (f - fbar) * (x * x - xp2) / (4.0 * y * g * np.sin(phase))
    norm_error = abs(xpc * xpc + xps * xps - xp2)
    delta_p = canonical_delta(np.arctan2(xps, xpc))
    q_p = xp2 / np.sin(theta23) ** 2
    p_truth = bmv_pair(L_km, E_GeV, q, delta, eta, 1, theta23)
    p_new = bmv_pair(L_km, E_GeV, q_p, delta_p, eta, 1, theta23)
    residual = float(np.max(np.abs(p_new - p_truth)))
    p_rounded = bmv_pair(L_km, E_GeV, 0.00298, 1.48 * np.pi, eta, 1, theta23)
    rounded_residual = float(np.max(np.abs(p_rounded - p_truth)))
    assert norm_error < 1e-14
    assert residual < 1e-14
    assert abs(q_p - 0.00298) < 1e-4
    assert abs(delta_p / np.pi - 1.48) < 0.01
    return {
        "point": "L=1290 km, Delta=3pi/4, q=0.01, delta=0, theta23=pi/4",
        "inputs": {"L_km": L_km, "E_GeV": E_GeV, "eta": eta, "q13": q, "delta": delta},
        "derived": {"q13_prime": float(q_p), "delta_prime_radians": float(delta_p),
                    "delta_prime_over_pi": float(delta_p / np.pi)},
        "xprime_norm_consistency": float(norm_error),
        "max_probability_residual": residual,
        "paper_rounded_pair": {"q13": 0.00298, "delta_over_pi": 1.48,
                               "max_probability_residual": rounded_residual},
        "probabilities": p_truth.tolist(),
    }


def check_half_pi_and_pi():
    eta = 1.5122409
    theta23 = np.pi / 4.0
    q = 0.01
    delta = 0.7
    rows = []
    for phase, label, delta_p in (
        (np.pi / 2.0, "Delta=pi/2", np.pi - delta),
        (np.pi, "Delta=pi", 2.0 * np.pi - delta),
    ):
        L_km = 1290.0
        E_GeV = PHASE_CONST * D31 * L_km / phase
        p_truth = bmv_pair(L_km, E_GeV, q, delta, eta, 1, theta23)
        p_deg = bmv_pair(L_km, E_GeV, q, delta_p, eta, 1, theta23)
        residual = float(np.max(np.abs(p_deg - p_truth)))
        assert residual < 1e-14
        rows.append({
            "label": label,
            "L_km": L_km,
            "E_GeV": E_GeV,
            "eta": eta,
            "q13": q,
            "delta": delta,
            "delta_prime": float(delta_p),
            "max_probability_residual": residual,
        })
    return rows


def check_mass_hierarchy():
    L_km = 730.0
    eta = 1.2844
    phase = np.pi / 2.0
    E_GeV = PHASE_CONST * D31 * L_km / phase
    theta23 = np.pi / 4.0
    q = 0.01
    delta = 0.0
    _, _, f, fbar, g = coefficients(L_km, E_GeV, eta)
    x = np.sin(theta23) * np.sqrt(q)
    y = ALPHA * np.cos(theta23) * SIN2T12
    s_phase = np.sin(phase)
    u = (x * x * (f * f + fbar * fbar - f * fbar)
         - 2.0 * y * g * (f - fbar) * x * np.sin(delta) * s_phase) / (f * fbar)
    v = (x * np.sin(delta) * (f * f + fbar * fbar - f * fbar) / (f * fbar)
         - x * x * (f * f + fbar * fbar) * (f - fbar)
         / (s_phase * f * fbar * 2.0 * y * g))
    xp = np.sqrt(u)
    sin_dp = v / xp
    cos_dp = np.sqrt(max(0.0, 1.0 - sin_dp * sin_dp))
    delta_p = canonical_delta(np.arctan2(sin_dp, cos_dp))
    q_p = u / np.sin(theta23) ** 2
    p_no = bmv_pair(L_km, E_GeV, q, delta, eta, 1, theta23)
    p_io = bmv_pair(L_km, E_GeV, q_p, delta_p, eta, -1, theta23)
    residual = float(np.max(np.abs(p_io - p_no)))
    sin_25 = -x * (f * f + fbar * fbar) * (f - fbar) / (
        f * fbar * 2.0 * y * g * s_phase
    ) * np.sqrt(f * fbar / (f * f + fbar * fbar - f * fbar))
    eq25_residual = abs(sin_dp - sin_25)
    assert residual < 1e-14
    assert eq25_residual < 1e-14
    return {
        "point": "L=730 km, Delta=pi/2, q=0.01, delta=0, theta23=pi/4, NO to IO",
        "inputs": {"L_km": L_km, "E_GeV": E_GeV, "eta": eta, "q13": q, "delta": delta},
        "derived": {"q13_prime": float(q_p), "delta_prime_radians": float(delta_p),
                    "sin_delta_prime": float(sin_dp)},
        "eq25_residual": float(eq25_residual),
        "max_probability_residual": residual,
        "no_probabilities": p_no.tolist(),
        "io_probabilities": p_io.tolist(),
    }


def check_octant():
    L_km = 1290.0
    eta = 1.5122409
    phase = np.pi / 2.0
    E_GeV = PHASE_CONST * D31 * L_km / phase
    sin_theta23 = 0.585
    cos_theta23 = np.sqrt(1.0 - sin_theta23 ** 2)
    theta23 = np.arcsin(sin_theta23)
    theta23_prime = np.pi / 2.0 - theta23
    q = 0.01
    delta = 0.0
    _, _, f, fbar, g = coefficients(L_km, E_GeV, eta)
    tan2 = (sin_theta23 / cos_theta23) ** 2
    q_p = q * tan2 + ALPHA * ALPHA * g * g * SIN2_2T12 * (1.0 - tan2) / (f * fbar)
    cot2 = (cos_theta23 ** 2 - sin_theta23 ** 2) / (2.0 * sin_theta23 * cos_theta23)
    rhs = np.sqrt(q) * np.sin(delta) + ALPHA * g * (f - fbar) * SIN2T12 * cot2 / (
        f * fbar * np.sin(phase)
    )
    sin_dp = rhs / np.sqrt(q_p)
    cos_dp = np.sqrt(max(0.0, 1.0 - sin_dp * sin_dp))
    delta_p = canonical_delta(np.arctan2(sin_dp, cos_dp))
    p_truth = bmv_pair(L_km, E_GeV, q, delta, eta, 1, theta23)
    p_deg = bmv_pair(L_km, E_GeV, q_p, delta_p, eta, 1, theta23_prime)
    residual = float(np.max(np.abs(p_deg - p_truth)))
    assert residual < 1e-14
    assert abs(q_p - 0.0055) < 1e-4
    return {
        "point": "L=1290 km, Delta=pi/2, q=0.01, delta=0, sin(theta23)=0.585 to upper octant",
        "inputs": {"L_km": L_km, "E_GeV": E_GeV, "eta": eta, "q13": q, "delta": delta,
                   "sin_theta23": sin_theta23},
        "derived": {"q13_prime": float(q_p), "delta_prime_radians": float(delta_p),
                    "sin_delta_prime": float(sin_dp)},
        "max_probability_residual": residual,
        "probabilities": p_truth.tolist(),
    }


def main():
    result = {
        "scope": "analytic matching-condition check for Eqs. (20)-(27) using historical constants",
        "constants": {"phase_constant": PHASE_CONST, "matter_constant": MATTER_CONST,
                      "dm21_eV2": D21, "abs_dm31_eV2": D31,
                      "sin2_2theta12": SIN2_2T12},
        "intrinsic_delta_theta13": check_intrinsic(),
        "half_pi_and_pi_cases": check_half_pi_and_pi(),
        "mass_hierarchy": check_mass_hierarchy(),
        "octant": check_octant(),
    }
    result["max_probability_residual"] = max(
        result["intrinsic_delta_theta13"]["max_probability_residual"],
        result["mass_hierarchy"]["max_probability_residual"],
        result["octant"]["max_probability_residual"],
        max(row["max_probability_residual"] for row in result["half_pi_and_pi_cases"]),
    )
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("intrinsic q'=", result["intrinsic_delta_theta13"]["derived"]["q13_prime"],
          "delta'/pi=", result["intrinsic_delta_theta13"]["derived"]["delta_prime_over_pi"],
          "resid=", result["intrinsic_delta_theta13"]["max_probability_residual"])
    print("paper rounded pair residual=",
          result["intrinsic_delta_theta13"]["paper_rounded_pair"]["max_probability_residual"])
    print("mass hierarchy q'=", result["mass_hierarchy"]["derived"]["q13_prime"],
          "sin delta'=", result["mass_hierarchy"]["derived"]["sin_delta_prime"],
          "resid=", result["mass_hierarchy"]["max_probability_residual"])
    print("octant q'=", result["octant"]["derived"]["q13_prime"],
          "delta'=", result["octant"]["derived"]["delta_prime_radians"],
          "resid=", result["octant"]["max_probability_residual"])
    print("overall max probability residual=", result["max_probability_residual"])
    print("saved:", OUT)


if __name__ == "__main__":
    main()
