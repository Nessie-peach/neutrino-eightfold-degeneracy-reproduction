import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import bmv_core as core

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DELTAS = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
THRESHOLD = 5.0e-4


def pointwise_error(L, E, theta12, theta13, theta23, q13, eta):
    nL, nE = len(L), len(E)
    errors = np.zeros((nL, nE))
    rels = np.zeros((nL, nE))
    configs = []
    for ordering in (1, -1):
        for anti in (False, True):
            for delta in DELTAS:
                configs.append((ordering, anti, delta))
    labels = np.full((nL, nE), -1, dtype=int)
    L2 = L[:, None]
    E2 = E[None, :]
    for config_index, (ordering, anti, delta) in enumerate(configs):
        approx = core.analytic_mue_probs(
            L2, E2, q13, delta, theta23, ordering, eta
        )
        p_an = approx["P_mue_nubar"] if anti else approx["P_mue_nu"]
        probs, _ = core.exact_probs_over_grid(
            L2, E2, theta12, theta13, theta23, delta, ordering, eta, anti=anti
        )
        p_ex = probs[..., 0, 1]
        diff = np.abs(p_an - p_ex)
        rel = np.where(p_ex > 1.0e-12, diff / p_ex, 0.0)
        mask = diff > errors
        errors[mask] = diff[mask]
        rels[mask] = rel[mask]
        labels[mask] = config_index
    return errors, rels, configs, labels


def independent_checks(L, E, theta12, theta13, theta23, delta, ordering, eta, anti):
    H = core.hamiltonian_mass2(
        theta12, theta13, theta23, delta, ordering, eta, E, anti=anti
    )
    assert np.max(np.abs(H - H.conj().T)) < 1.0e-18
    p_exact, S = core.exact_probability_matrix(
        L, E, theta12, theta13, theta23, delta, ordering, eta, anti=anti
    )
    p_eigh = float(p_exact[0, 1])
    S_expm = expm(-1j * 2.0 * core.PHASE_COEFF * L / E * H)
    p_expm = float(abs(S_expm[0, 1]) ** 2)
    rate = 2.0 * core.PHASE_COEFF / E

    def rhs(x, psi):
        return -1j * rate * (H @ psi)

    psi0 = np.zeros(3, dtype=complex)
    psi0[1] = 1.0
    solution = solve_ivp(rhs, (0.0, L), psi0, rtol=1.0e-12, atol=1.0e-14)
    assert solution.success
    p_ode = float(abs(solution.y[0, -1]) ** 2)
    return {
        "unitarity_error": float(np.max(np.abs(S.conj().T @ S - np.eye(3)))),
        "p_eigh": p_eigh,
        "p_expm": p_expm,
        "p_ode": p_ode,
        "abs_diff_expm_vs_eigh": float(abs(p_expm - p_eigh)),
        "abs_diff_ode_vs_eigh": float(abs(p_ode - p_eigh)),
        "H_hermiticity_error": float(np.max(np.abs(H - H.conj().T))),
    }


def main():
    np.random.seed(20261219)
    RESULTS.mkdir(parents=True, exist_ok=True)
    theta12 = core.theta12_from_sin2_2theta12(core.SIN2_2THETA12)
    theta13 = float(core.theta13_from_sin2_2theta13(0.01))
    theta23 = np.pi / 4.0
    nL = nE = 200
    L = np.geomspace(100.0, 4000.0, nL)
    E = np.geomspace(0.5, 20.0, nE)
    eta = core.eta_from_table_iv(L)
    errors, rels, configs, labels = pointwise_error(
        L, E, theta12, theta13, theta23, 0.01, eta[:, None]
    )
    idx = np.unravel_index(int(np.argmax(errors)), errors.shape)
    worst_L, worst_E = float(L[idx[0]]), float(E[idx[1]])
    worst_err = float(errors[idx])
    worst_rel = float(rels[idx])
    worst_ordering, worst_anti, worst_delta = configs[int(labels[idx])]
    point_checks = independent_checks(
        worst_L, worst_E, theta12, theta13, theta23, worst_delta,
        worst_ordering, float(eta[idx[0]]), worst_anti,
    )
    above = errors > THRESHOLD
    safe_e_min = {}
    for L_cut in (100.0, 300.0, 730.0, 1290.0, 2000.0, 3000.0, 3500.0, 4000.0):
        i = int(np.argmin(np.abs(L - L_cut)))
        safe_here = ~above[i]
        ok_from_end = np.logical_and.accumulate(safe_here[::-1])[::-1]
        indices = np.flatnonzero(ok_from_end)
        safe_e_min[f"L_{L_cut:g}km"] = (
            float(E[indices[0]]) if indices.size else None
        )
    safe_l_max = {}
    for E_cut in (0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 5.0, 20.0):
        j = int(np.argmin(np.abs(E - E_cut)))
        bad = np.flatnonzero(errors[:, j] > THRESHOLD)
        if bad.size == 0:
            safe_l_max[f"E_{E_cut:g}GeV"] = 4000.0
        elif bad[0] == 0:
            safe_l_max[f"E_{E_cut:g}GeV"] = 0.0
        else:
            safe_l_max[f"E_{E_cut:g}GeV"] = float(L[bad[0] - 1])
    map_path = RESULTS / "validity_map_200x200.csv"
    with map_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["L_km", "E_GeV", "max_abs_diff_over_delta_ordering_anti"])
        for i in range(nL):
            for j in range(nE):
                writer.writerow([f"{L[i]:.10g}", f"{E[j]:.10g}", f"{errors[i, j]:.8e}"])
    # Paper Fig. 11 fixes E=5 GeV and varies L; compute its own grid.
    L_fig11 = np.linspace(100.0, 4000.0, 391)
    E_fig11 = np.full_like(L_fig11, 5.0)
    eta_fig11 = core.eta_from_table_iv(L_fig11)
    e_fig11 = np.zeros(len(L_fig11))
    for ordering in (1, -1):
        for anti in (False, True):
            for delta in DELTAS:
                approx = core.analytic_mue_probs(
                    L_fig11, E_fig11, 0.01, delta, theta23, ordering, eta_fig11
                )
                p_an = approx["P_mue_nubar"] if anti else approx["P_mue_nu"]
                probs, _ = core.exact_probs_over_grid(
                    L_fig11, E_fig11, theta12, theta13, theta23, delta, ordering,
                    eta_fig11, anti=anti,
                )
                e_fig11 = np.maximum(e_fig11, np.abs(p_an - probs[..., 0, 1]))
    fig11_max = float(np.max(e_fig11))
    fig11_worst_L = float(L_fig11[int(np.argmax(e_fig11))])
    L_fig14 = np.full(501, 2900.0)
    E_fig14 = np.linspace(0.5, 20.0, 501)
    eta_fig14 = np.full_like(E_fig14, float(core.eta_from_table_iv(2900.0)))
    e_fig14 = np.zeros_like(E_fig14)
    for ordering in (1, -1):
        for anti in (False, True):
            for delta in DELTAS:
                approx = core.analytic_mue_probs(
                    L_fig14, E_fig14, 0.01, delta, theta23, ordering, eta_fig14
                )
                p_an = approx["P_mue_nubar"] if anti else approx["P_mue_nu"]
                probs, _ = core.exact_probs_over_grid(
                    L_fig14, E_fig14, theta12, theta13, theta23, delta, ordering,
                    eta_fig14, anti=anti,
                )
                e_fig14 = np.maximum(e_fig14, np.abs(p_an - probs[..., 0, 1]))
    fig14_max = float(np.max(e_fig14))
    fig14_worst_E = float(E_fig14[int(np.argmax(e_fig14))])
    result = {
        "scope": (
            "Domain-of-validity audit of literal Eqs. (9)-(16) against exact 3x3 "
            "constant-density diagonalization using Table IV eta(L)."
        ),
        "historical_parameters": {
            "sin2_2theta13": 0.01,
            "sin2_2theta23": 1.0,
            "sin2_2theta12": 0.8,
            "dm21_eV2": core.DM21_EV2,
            "dm31_abs_eV2": core.DM31_ABS_EV2,
            "delta_values_rad": DELTAS,
        },
        "dense_grid": {
            "n_L": nL,
            "n_E": nE,
            "L_km": [100.0, 4000.0],
            "E_GeV": [0.5, 20.0],
            "spacing": "geometric",
        },
        "overall_max_abs_diff": worst_err,
        "overall_max_relative_error": worst_rel,
        "worst_point": {
            "L_km": worst_L,
            "E_GeV": worst_E,
            "eta": float(eta[idx[0]]),
            "delta_rad": float(worst_delta),
            "ordering": int(worst_ordering),
            "anti": bool(worst_anti),
            "max_relative_error_at_point": worst_rel,
        },
        "threshold_abs_diff": THRESHOLD,
        "fraction_grid_above_threshold": float(np.mean(above)),
        "independent_checks_at_worst_point": point_checks,
        "paper_Fig11_slice_E5GeV_vary_L": {
            "max_abs_diff": fig11_max,
            "L_km_at_max": fig11_worst_L,
        },
        "paper_Fig14_slice_L2900km_vary_E": {
            "max_abs_diff": fig14_max,
            "E_GeV_at_max": fig14_worst_E,
        },
        "minimum_energy_for_threshold_by_fixed_L": safe_e_min,
        "maximum_baseline_for_threshold_by_fixed_E": safe_l_max,
        "map_file": str(map_path.relative_to(ROOT)),
    }
    out = RESULTS / "validity_domain.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("overall:", worst_err, "at L,E:", worst_L, worst_E)
    print("independent checks:", point_checks)
    print("Fig11 E=5 slice max:", fig11_max, "at L", fig11_worst_L)
    print("Fig14 L=2900 slice max:", fig14_max, "at E", fig14_worst_E)
    print("fraction above:", float(np.mean(above)))
    print("safe E min by fixed L:", safe_e_min)
    print("safe L max by fixed E:", safe_l_max)
    return result


if __name__ == "__main__":
    main()
