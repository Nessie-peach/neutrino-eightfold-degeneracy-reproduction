import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import bmv_core as core
import prem_model as pm

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def layered_prem_probabilities(
    L_km,
    E_GeV,
    theta12,
    theta13,
    theta23,
    delta,
    ordering,
    eta_layers,
    anti=False,
    dm21=core.DM21_EV2,
    dm31_abs=core.DM31_ABS_EV2,
):
    if ordering not in (1, -1):
        raise ValueError("ordering must be +1 or -1")
    etas = np.asarray(eta_layers, dtype=float)
    n = len(etas)
    U = core.pmns_matrix(theta12, theta13, theta23, delta)
    V = U.conj() if anti else U
    M0 = V @ np.diag([0.0, dm21, ordering * dm31_abs]) @ V.conj().T
    H = np.broadcast_to(M0, (n, 3, 3)).copy()
    H[:, 0, 0] += core.MATTER_COEFF * etas * E_GeV * (-1.0 if anti else 1.0)
    vals, W = np.linalg.eigh(H)
    layer_length = L_km / n
    phases = np.exp(
        -1j * 2.0 * core.PHASE_COEFF * layer_length / E_GeV * vals
    )
    layer_U = (W * phases[:, None, :]) @ np.swapaxes(W.conj(), -1, -2)
    S = np.eye(3, dtype=complex)
    for matrix in layer_U:
        S = matrix @ S
    return np.abs(S) ** 2, S


def ode_prem_probabilities(
    L_km,
    E_GeV,
    theta12,
    theta13,
    theta23,
    delta,
    ordering,
    ye=0.5,
    anti=False,
    segments=None,
    dm21=core.DM21_EV2,
    dm31_abs=core.DM31_ABS_EV2,
    rtol=1.0e-11,
    atol=1.0e-13,
):
    if segments is None:
        segments = pm.parse_prem_segments()
    U = core.pmns_matrix(theta12, theta13, theta23, delta)
    V = U.conj() if anti else U
    M0 = V @ np.diag([0.0, dm21, ordering * dm31_abs]) @ V.conj().T
    rate = 2.0 * core.PHASE_COEFF / E_GeV
    sign = -1.0 if anti else 1.0

    def rhs(s_km, psi):
        depth = pm.chord_depth(np.array([s_km]), L_km)
        rho = pm.prem_density_depth(depth, segments=segments)[0]
        eta = ye * rho
        H = M0.copy()
        H[0, 0] += core.MATTER_COEFF * eta * E_GeV * sign
        return -1j * rate * (H @ psi)

    initial = np.zeros(3, dtype=complex)
    initial[1] = 1.0
    solution = solve_ivp(
        rhs, (0.0, L_km), initial, rtol=rtol, atol=atol, method="DOP853"
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    psi = solution.y[:, -1]
    probabilities = np.abs(psi) ** 2
    return probabilities, float(abs(psi[0]) ** 2)


def calibration_table():
    segments = pm.parse_prem_segments()
    baselines = [730.0] + [float(x) for x in range(900, 4001, 100)]
    rows = []
    for L in baselines:
        eta_table = float(core.eta_from_table_iv(L))
        eta_prem = pm.chord_average_eta(L, ye=0.5, segments=segments)
        rows.append(
            {
                "L_km": L,
                "eta_table_iv": eta_table,
                "eta_prem_ye0p5": eta_prem,
                "ratio_prem_over_table": eta_prem / eta_table,
            }
        )
    ratios = np.array([row["ratio_prem_over_table"] for row in rows])
    mean_ratio = float(np.mean(ratios))
    effective_ye = 0.5 / mean_ratio
    ratios_cal = []
    for row in rows:
        ratio = row["eta_prem_ye0p5"] * effective_ye / 0.5 / row["eta_table_iv"]
        ratios_cal.append(ratio)
    quad_convergence = {}
    for L in (730.0, 1290.0, 4000.0, 9300.0):
        values = [
            pm.chord_average_eta(L, ye=0.5, segments=segments, gauss_order=order)
            for order in (4, 8, 16, 32)
        ]
        quad_convergence[f"L_{L:g}km"] = {
            "gauss_order_4": values[0],
            "gauss_order_8": values[1],
            "gauss_order_16": values[2],
            "gauss_order_32": values[3],
            "max_diff_vs_order_32": float(max(abs(v - values[-1]) for v in values)),
        }
    return {
        "prem_source": {
            "path": str(pm.DATA_PATH.relative_to(ROOT)),
            "url": (
                "https://raw.githubusercontent.com/obspy/obspy/"
                "92fd0283a2a4af909d072afc774d45663187ed0c/obspy/taup/data/prem.nd"
            ),
            "commit": "92fd0283a2a4af909d072afc774d45663187ed0c",
            "sha256": pm.prem_sha256(),
            "retrieved_on": "2026-12-19",
            "density_column": "4th numeric column (g/cm^3)",
            "citation": "Dziewonski & Anderson 1981, Phys. Earth Planet. Inter. 25, 297-356",
        },
        "chord_geometry": (
            "Straight chord between two surface points separated by L; "
            "depth(s) = R - sqrt((R^2 - (L/2)^2) + (s - L/2)^2), R = 6371 km."
        ),
        "ye_convention": "0.5 baseline; effective uniform Ye from Table IV ratio also recorded.",
        "rows": rows,
        "ratio_mean": mean_ratio,
        "ratio_min": float(np.min(ratios)),
        "ratio_max": float(np.max(ratios)),
        "relative_spread_std_over_mean": float(np.std(ratios) / mean_ratio),
        "effective_uniform_ye": effective_ye,
        "max_relative_table_deviation_after_effective_ye": float(
            np.max(np.abs(np.array(ratios_cal) - 1.0))
        ),
        "quadrature_convergence": quad_convergence,
    }


def convergence_table():
    segments = pm.parse_prem_segments()
    theta12 = np.pi / 6.0
    theta13 = float(core.theta13_from_sin2_2theta13(0.01))
    theta23 = 0.25 * np.pi
    dm31_abs = 3.5e-3
    rows = []
    for L in (1290.0, 4000.0, 7300.0, 9300.0):
        for anti in (False, True):
            delta = 0.5 * np.pi
            values = []
            for n_layers in (100, 200, 400, 800, 1600):
                etas = pm.chord_layer_etas(
                    L, n_layers, ye=0.5, segments=segments, gauss_order=4
                )
                probs, _ = layered_prem_probabilities(
                    L, 5.0, theta12, theta13, theta23, delta, 1,
                    etas, anti=anti, dm31_abs=dm31_abs,
                )
                values.append(float(probs[0, 1]))
            rows.append(
                {
                    "L_km": L,
                    "anti": anti,
                    "n_layers": [100, 200, 400, 800, 1600],
                    "P_mue": values,
                    "max_abs_diff_vs_1600": float(
                        max(abs(v - values[-1]) for v in values)
                    ),
                }
            )
    return rows


def ode_checks():
    segments = pm.parse_prem_segments()
    theta12 = np.pi / 6.0
    theta13 = float(core.theta13_from_sin2_2theta13(0.01))
    theta23 = 0.25 * np.pi
    dm31_abs = 3.5e-3
    rows = []
    for L in (1290.0, 4000.0, 7300.0):
        delta = 0.5 * np.pi
        etas = pm.chord_layer_etas(
            L, 1600, ye=0.5, segments=segments, gauss_order=4
        )
        for anti in (False, True):
            p_layered, _ = layered_prem_probabilities(
                L, 5.0, theta12, theta13, theta23, delta, 1,
                etas, anti=anti, dm31_abs=dm31_abs,
            )
            p_ode, p_ode_mue = ode_prem_probabilities(
                L, 5.0, theta12, theta13, theta23, delta, 1,
                ye=0.5, anti=anti, segments=segments, dm31_abs=dm31_abs,
            )
            rows.append(
                {
                    "L_km": L,
                    "anti": anti,
                    "p_mue_layered_1600": float(p_layered[0, 1]),
                    "p_mue_ode": p_ode_mue,
                    "abs_diff_p_mue": float(abs(p_layered[0, 1] - p_ode_mue)),
                    "max_probability_vector_diff": float(
                        np.max(np.abs(p_layered[:, 1] - p_ode))
                    ),
                }
            )
    return rows


def fig15_profiles():
    segments = pm.parse_prem_segments()
    rows = []
    for L in (730.0, 2600.0, 4000.0, 7300.0, 9300.0):
        x = np.linspace(0.0, 1.0, 201)
        eta = pm.chord_eta_profile(x * L, L, ye=0.5, segments=segments)
        for frac, value in zip(x, eta):
            rows.append(
                {
                    "L_km": L,
                    "normalized_distance": float(frac),
                    "eta_ye0p5": float(value),
                }
            )
    return rows


def fig11_comparison():
    segments = pm.parse_prem_segments()
    dm31_abs = 3.5e-3
    dm21 = 5.0e-5
    theta12 = np.pi / 6.0
    theta13 = float(core.theta13_from_sin2_2theta13(0.01))
    theta23 = 0.25 * np.pi
    q12 = float(np.sin(2.0 * theta12) ** 2)
    deltas = [0.0, 0.5 * np.pi, np.pi, 1.75 * np.pi]
    L_values = np.arange(200.0, 10001.0, 100.0)
    n_layers = 400
    eta_avg_map = {
        float(L): pm.chord_average_eta(
            float(L), ye=0.5, segments=segments
        )
        for L in L_values
    }
    rows = []
    for L in L_values:
        L = float(L)
        eta_layers = pm.chord_layer_etas(
            L, n_layers, ye=0.5, segments=segments, gauss_order=4
        )
        eta_avg = eta_avg_map[L]
        for delta in deltas:
            for anti in (False, True):
                approx = core.analytic_mue_probs(
                    L, 5.0, 0.01, delta, theta23, 1, eta_avg,
                    q12=q12, dm21=dm21, dm31_abs=dm31_abs,
                )
                p_analytic = float(
                    approx["P_mue_nubar"] if anti else approx["P_mue_nu"]
                )
                p_prem_matrix, _ = layered_prem_probabilities(
                    L, 5.0, theta12, theta13, theta23, delta, 1,
                    eta_layers, anti=anti, dm21=dm21, dm31_abs=dm31_abs,
                )
                p_prem = float(p_prem_matrix[0, 1])
                p_const_matrix, _ = core.exact_probability_matrix(
                    L, 5.0, theta12, theta13, theta23, delta, 1, eta_avg,
                    anti=anti, dm21=dm21, dm31_abs=dm31_abs,
                )
                p_const = float(p_const_matrix[0, 1])
                rows.append(
                    {
                        "L_km": L,
                        "delta_rad": delta,
                        "anti": anti,
                        "P_analytic": p_analytic,
                        "P_prem_layered": p_prem,
                        "P_const_exact": p_const,
                        "abs_analytic_vs_prem": abs(p_analytic - p_prem),
                        "abs_const_vs_prem": abs(p_const - p_prem),
                        "eta_prem_avg": eta_avg,
                        "eta_table_iv": (
                            float(core.eta_from_table_iv(L))
                            if L <= 4000.0
                            else None
                        ),
                    }
                )
    def summarize(mask, field):
        selected = [row for row in rows if mask(row)]
        if not selected:
            return None
        best = max(selected, key=lambda row: row[field])
        return {
            "max_abs_diff": best[field],
            "L_km": best["L_km"],
            "delta_rad": best["delta_rad"],
            "anti": best["anti"],
        }
    summary = {
        "parameters": {
            "dm31_abs_eV2": dm31_abs,
            "dm21_eV2": dm21,
            "theta12_rad": theta12,
            "sin2_2theta12": q12,
            "sin2_2theta13": 0.01,
            "theta23_rad": theta23,
            "E_GeV": 5.0,
            "deltas_rad": deltas,
        },
        "L_grid": {
            "start_km": 200.0,
            "stop_km": 10000.0,
            "step_km": 100.0,
            "n_points": int(len(L_values)),
        },
        "n_layers": n_layers,
        "analytic_density": "PREM chord average eta(L) with Ye=0.5",
        "prem_layered_density": "400 equal layers with 4-point Gauss layer-average eta, Ye=0.5",
        "analytic_vs_prem_layered": {
            "L_le_4000km": summarize(lambda r: r["L_km"] <= 4000.0, "abs_analytic_vs_prem"),
            "4000_lt_L_le_5000km": summarize(
                lambda r: 4000.0 < r["L_km"] <= 5000.0, "abs_analytic_vs_prem"
            ),
            "5000_lt_L_le_10000km": summarize(
                lambda r: 5000.0 < r["L_km"] <= 10000.0, "abs_analytic_vs_prem"
            ),
            "all": summarize(lambda r: True, "abs_analytic_vs_prem"),
        },
        "const_exact_vs_prem_layered": {
            "L_le_4000km": summarize(lambda r: r["L_km"] <= 4000.0, "abs_const_vs_prem"),
            "4000_lt_L_le_5000km": summarize(
                lambda r: 4000.0 < r["L_km"] <= 5000.0, "abs_const_vs_prem"
            ),
            "5000_lt_L_le_10000km": summarize(
                lambda r: 5000.0 < r["L_km"] <= 10000.0, "abs_const_vs_prem"
            ),
            "all": summarize(lambda r: True, "abs_const_vs_prem"),
        },
    }
    rows_path = RESULTS / "prem_fig11_curves.csv"
    with rows_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        keys = list(rows[0].keys())
        writer.writerow(keys)
        for row in rows:
            writer.writerow([row[k] for k in keys])
    return summary, rows_path


def ye_sensitivity(effective_ye):
    segments = pm.parse_prem_segments()
    dm31_abs = 3.5e-3
    dm21 = 5.0e-5
    theta12 = np.pi / 6.0
    theta13 = float(core.theta13_from_sin2_2theta13(0.01))
    theta23 = 0.25 * np.pi
    q12 = float(np.sin(2.0 * theta12) ** 2)
    delta = np.pi
    rows = []
    for L in (1290.0, 4000.0, 5000.0, 7300.0):
        for label, ye in (("ye_0p5", 0.5), ("ye_effective", effective_ye)):
            eta_avg = pm.chord_average_eta(L, ye=ye, segments=segments)
            eta_layers = pm.chord_layer_etas(
                L, 800, ye=ye, segments=segments, gauss_order=4
            )
            approx = core.analytic_mue_probs(
                L, 5.0, 0.01, delta, theta23, 1, eta_avg,
                q12=q12, dm21=dm21, dm31_abs=dm31_abs,
            )
            p_prem_matrix, _ = layered_prem_probabilities(
                L, 5.0, theta12, theta13, theta23, delta, 1,
                eta_layers, anti=False, dm21=dm21, dm31_abs=dm31_abs,
            )
            p_const_matrix, _ = core.exact_probability_matrix(
                L, 5.0, theta12, theta13, theta23, delta, 1, eta_avg,
                anti=False, dm21=dm21, dm31_abs=dm31_abs,
            )
            rows.append(
                {
                    "L_km": L,
                    "ye_label": label,
                    "ye": ye,
                    "eta_avg": eta_avg,
                    "P_analytic": float(approx["P_mue_nu"]),
                    "P_prem_layered": float(p_prem_matrix[0, 1]),
                    "P_const_exact": float(p_const_matrix[0, 1]),
                    "abs_analytic_vs_prem": float(
                        abs(approx["P_mue_nu"] - p_prem_matrix[0, 1])
                    ),
                    "abs_const_vs_prem": float(
                        abs(p_const_matrix[0, 1] - p_prem_matrix[0, 1])
                    ),
                }
            )
    return rows


def main():
    np.random.seed(20261219)
    RESULTS.mkdir(parents=True, exist_ok=True)
    calibration = calibration_table()
    convergence = convergence_table()
    ode = ode_checks()
    profiles = fig15_profiles()
    fig11_summary, fig11_path = fig11_comparison()
    sensitivity = ye_sensitivity(calibration["effective_uniform_ye"])
    profiles_path = RESULTS / "prem_fig15_profiles.csv"
    with profiles_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["L_km", "normalized_distance", "eta_ye0p5"])
        for row in profiles:
            writer.writerow(
                [
                    row["L_km"],
                    f"{row['normalized_distance']:.10f}",
                    f"{row['eta_ye0p5']:.10f}",
                ]
            )
    summary = {
        "scope": (
            "PREM layered numerical propagation and Appendix comparison for "
            "hep-ph/0112119 using historical parameters; Table IV calibration."
        ),
        "calibration": calibration,
        "layer_convergence": convergence,
        "ode_checks": ode,
        "fig11_comparison": fig11_summary,
        "ye_sensitivity": sensitivity,
        "files": {
            "fig11_curves_csv": str(fig11_path.relative_to(ROOT)),
            "fig15_profiles_csv": str(profiles_path.relative_to(ROOT)),
        },
    }
    out = RESULTS / "prem_validation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("calibration ratio mean/min/max:",
          calibration["ratio_mean"], calibration["ratio_min"], calibration["ratio_max"])
    print("effective uniform Ye:", calibration["effective_uniform_ye"])
    print("max table deviation after effective Ye:",
          calibration["max_relative_table_deviation_after_effective_ye"])
    print("layer convergence max diff vs 1600:",
          max(row["max_abs_diff_vs_1600"] for row in convergence))
    print("ODE check max p_mue diff:",
          max(row["abs_diff_p_mue"] for row in ode))
    print("ODE check max probability vector diff:",
          max(row["max_probability_vector_diff"] for row in ode))
    print("fig11 analytic vs prem layered:", json.dumps(
        fig11_summary["analytic_vs_prem_layered"], indent=1))
    print("fig11 const vs prem layered:", json.dumps(
        fig11_summary["const_exact_vs_prem_layered"], indent=1))
    print("ye sensitivity rows:")
    for row in sensitivity:
        print(
            row["L_km"], row["ye_label"], "eta_avg=", row["eta_avg"],
            "abs_an_prem=", row["abs_analytic_vs_prem"],
            "abs_const_prem=", row["abs_const_vs_prem"],
        )
    print("saved:", out, fig11_path, profiles_path)
    return summary


if __name__ == "__main__":
    main()
