import csv
import json
from pathlib import Path

import numpy as np

import bmv_core as core

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PRECHECK_DIR = ROOT.parent / "prechecks"

DELTAS = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
THRESHOLD = 5.0e-4


def log_grid(n_points):
    E = np.geomspace(0.5, 20.0, n_points)
    L = np.geomspace(100.0, 4000.0, n_points)
    return L, E


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return native(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return value


def channel_label(ordering, anti):
    ordering_name = "NO" if ordering == 1 else "IO"
    return f"{ordering_name}_{'nubar' if anti else 'nu'}"


def run_grid(
    n_points,
    q13,
    q23,
    theta23,
    deltas,
    store_histories=False,
    record_channel_table=None,
):
    L, E = log_grid(n_points)
    theta12 = core.theta12_from_sin2_2theta12(core.SIN2_2THETA12)
    theta13 = float(core.theta13_from_sin2_2theta13(q13))
    L2 = L[:, None]
    E2 = E[None, :]
    eta2 = core.eta_from_table_iv(L2)
    eta2 = np.broadcast_to(eta2, (n_points, n_points))
    channel_data = {}
    for ordering in (1, -1):
        for anti in (False, True):
            label = channel_label(ordering, anti)
            all_abs = []
            all_exact = []
            all_analytic = []
            per_delta = {}
            for delta in deltas:
                analytic_dict = core.analytic_mue_probs(
                    L2, E2, q13, delta, theta23, ordering, eta2
                )
                analytic = (
                    analytic_dict["P_mue_nubar"]
                    if anti
                    else analytic_dict["P_mue_nu"]
                )
                probs, _ = core.exact_probs_over_grid(
                    L2, E2, theta12, theta13, theta23, delta, ordering, eta2, anti=anti
                )
                exact = probs[..., 0, 1]
                diff = np.abs(analytic - exact)
                max_idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
                per_delta[str(delta)] = {
                    "max_abs_diff": float(diff[max_idx]),
                    "E_GeV_at_max": float(E[max_idx[1]]),
                    "L_km_at_max": float(L[max_idx[0]]),
                    "P_exact_at_max": float(exact[max_idx]),
                    "P_analytic_at_max": float(analytic[max_idx]),
                }
                if store_histories:
                    all_abs.append(diff)
                    all_exact.append(exact)
                    all_analytic.append(analytic)
            flat_abs = np.concatenate([d.ravel() for d in all_abs]) if store_histories else None
            flat_exact = np.concatenate([e.ravel() for e in all_exact]) if store_histories else None
            if store_histories:
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = np.where(flat_exact > 0.0, flat_abs / flat_exact, np.nan)
                raw_rel = float(np.nanmax(rel))
                raw_rel_idx = int(np.nanargmax(rel))
                rel_ge_1e3 = flat_abs[flat_exact >= 1.0e-3] / flat_exact[flat_exact >= 1.0e-3]
                rel_ge_1e2 = flat_abs[flat_exact >= 1.0e-2] / flat_exact[flat_exact >= 1.0e-2]
                rel_1e3 = float(np.max(rel_ge_1e3)) if rel_ge_1e3.size else None
                rel_1e2 = float(np.max(rel_ge_1e2)) if rel_ge_1e2.size else None
                max_abs_val = float(np.max(flat_abs))
                max_idx = int(np.argmax(flat_abs))
                channel_data[label] = {
                    "max_abs_diff": max_abs_val,
                    "rms_abs_diff": float(np.sqrt(np.mean(flat_abs ** 2))),
                    "median_abs_diff": float(np.median(flat_abs)),
                    "q95_abs_diff": float(np.quantile(flat_abs, 0.95)),
                    "max_relative_error_all_points": raw_rel,
                    "P_exact_at_raw_max_relative": float(flat_exact[raw_rel_idx]),
                    "max_relative_error_P_exact_ge_1e-3": rel_1e3,
                    "max_relative_error_P_exact_ge_1e-2": rel_1e2,
                    "P_exact_at_max_abs": float(flat_exact[max_idx]),
                    "fraction_above_threshold": float(np.mean(flat_abs > THRESHOLD)),
                    "per_delta": per_delta,
                }
                channel_data[label]["_flat_abs"] = flat_abs
                channel_data[label]["_flat_exact"] = flat_exact
            else:
                channel_data[label] = {
                    "per_delta": per_delta,
                    "max_abs_diff": max(
                        entry["max_abs_diff"] for entry in per_delta.values()
                    ),
                }
    if store_histories:
        overall_max = max(d["max_abs_diff"] for d in channel_data.values())
    else:
        overall_max = max(d["max_abs_diff"] for d in channel_data.values())
    return channel_data, overall_max


def write_error_tables(channel_data):
    detailed_path = RESULTS / "grid_error_by_channel_delta.csv"
    with detailed_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "channel",
                "delta_rad",
                "max_abs_diff",
                "L_km_at_max",
                "E_GeV_at_max",
                "P_exact_at_max",
                "P_analytic_at_max",
            ]
        )
        for label, entry in channel_data.items():
            for delta_key, sub in entry["per_delta"].items():
                writer.writerow(
                    [
                        label,
                        delta_key,
                        f"{sub['max_abs_diff']:.12e}",
                        f"{sub['L_km_at_max']:.12g}",
                        f"{sub['E_GeV_at_max']:.12g}",
                        f"{sub['P_exact_at_max']:.12e}",
                        f"{sub['P_analytic_at_max']:.12e}",
                    ]
                )
    summary_path = RESULTS / "grid_error_summary.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "channel",
                "max_abs_diff",
                "rms_abs_diff",
                "median_abs_diff",
                "q95_abs_diff",
                "max_relative_error_all_points",
                "max_relative_error_P_exact_ge_1e-3",
                "max_relative_error_P_exact_ge_1e-2",
                "P_exact_at_max_abs",
                "fraction_above_5e-4",
            ]
        )
        for label, entry in channel_data.items():
            writer.writerow(
                [
                    label,
                    f"{entry['max_abs_diff']:.12e}",
                    f"{entry['rms_abs_diff']:.12e}",
                    f"{entry['median_abs_diff']:.12e}",
                    f"{entry['q95_abs_diff']:.12e}",
                    f"{entry['max_relative_error_all_points']:.12e}",
                    "" if entry["max_relative_error_P_exact_ge_1e-3"] is None
                    else f"{entry['max_relative_error_P_exact_ge_1e-3']:.12e}",
                    "" if entry["max_relative_error_P_exact_ge_1e-2"] is None
                    else f"{entry['max_relative_error_P_exact_ge_1e-2']:.12e}",
                    f"{entry['P_exact_at_max_abs']:.12e}",
                    f"{entry['fraction_above_threshold']:.12e}",
                ]
            )
    return detailed_path, summary_path


def precheck_cross_check():
    theta12 = core.theta12_from_sin2_2theta12(0.8)
    theta23 = 0.25 * np.pi
    classical = json.loads(
        (PRECHECK_DIR / "classical_input_precheck.json").read_text()
    )
    L = float(classical["L_km"])
    eta = float(classical["eta"])
    max_approx_discrepancy = 0.0
    max_exact_discrepancy = 0.0
    for case in classical["cases"]:
        E = float(case["E_GeV"])
        q13 = float(case["sin2_2theta13"])
        delta = float(case["delta"])
        theta13 = float(core.theta13_from_sin2_2theta13(q13))
        approx = core.analytic_mue_probs(L, E, q13, delta, theta23, 1, eta)
        exact_nu, _ = core.exact_probability_matrix(
            L, E, theta12, theta13, theta23, delta, 1, eta, anti=False
        )
        exact_nb, _ = core.exact_probability_matrix(
            L, E, theta12, theta13, theta23, delta, 1, eta, anti=True
        )
        ours_approx = [float(approx["P_mue_nu"]), float(approx["P_mue_nubar"])]
        ours_exact = [float(exact_nu[0, 1]), float(exact_nb[0, 1])]
        max_approx_discrepancy = max(
            max_approx_discrepancy,
            max(abs(a - b) for a, b in zip(ours_approx, case["approximate"])),
        )
        max_exact_discrepancy = max(
            max_exact_discrepancy,
            max(abs(a - b) for a, b in zip(ours_exact, case["exact"])),
        )
    witness = json.loads(
        (PRECHECK_DIR / "eightfold_scope_precheck.json").read_text()
    )
    inputs = witness["inputs"]
    target = witness["exact_target"]
    max_witness_residual = 0.0
    for solution in witness["solutions"]:
        theta13 = float(core.theta13_from_sin2_2theta13(solution["exact_q"]))
        delta = float(solution["exact_delta_radians"])
        theta23_sol = float(solution["theta23_radians"])
        probs_nu, _ = core.exact_probability_matrix(
            inputs["L_km"],
            inputs["E_GeV"],
            theta12,
            theta13,
            theta23_sol,
            delta,
            solution["ordering"],
            inputs["eta"],
            anti=False,
            dm21=inputs["dm21_eV2"],
            dm31_abs=inputs["abs_dm31_eV2"],
        )
        probs_nb, _ = core.exact_probability_matrix(
            inputs["L_km"],
            inputs["E_GeV"],
            theta12,
            theta13,
            theta23_sol,
            delta,
            solution["ordering"],
            inputs["eta"],
            anti=True,
            dm21=inputs["dm21_eV2"],
            dm31_abs=inputs["abs_dm31_eV2"],
        )
        residual = max(
            abs(float(probs_nu[0, 1]) - target[0]),
            abs(float(probs_nb[0, 1]) - target[1]),
        )
        max_witness_residual = max(max_witness_residual, residual)
    return {
        "classical_24_points": {
            "max_analytic_discrepancy_vs_precheck": max_approx_discrepancy,
            "max_exact_discrepancy_vs_precheck": max_exact_discrepancy,
        },
        "eightfold_witness": {
            "max_exact_probability_residual_vs_target": max_witness_residual,
            "n_solutions_checked": len(witness["solutions"]),
        },
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.random.seed(20261219)
    theta23_benchmark = float(core.theta23_from_sin2_2theta23(1.0, "lower"))
    primary_channels, primary_max = run_grid(
        n_points=50,
        q13=0.01,
        q23=1.0,
        theta23=theta23_benchmark,
        deltas=DELTAS,
        store_histories=True,
    )
    detailed_path, summary_path = write_error_tables(primary_channels)
    for entry in primary_channels.values():
        entry.pop("_flat_abs", None)
        entry.pop("_flat_exact", None)

    refinement = {}
    for n in (30, 80):
        _, max_value = run_grid(
            n_points=n,
            q13=0.01,
            q23=1.0,
            theta23=theta23_benchmark,
            deltas=DELTAS,
            store_histories=False,
        )
        refinement[f"n_{n}x{n}"] = max_value
    refinement["n_50x50"] = primary_max

    stress = {}
    stress_specs = [
        ("q13_0p00298", 0.00298, 1.0, "lower"),
        ("q23_0p9_lower", 0.01, 0.9, "lower"),
        ("q23_0p9_upper", 0.01, 0.9, "upper"),
        ("q13_0p1_chooz_boundary", 0.10, 1.0, "lower"),
    ]
    for name, q13, q23, octant in stress_specs:
        clean_name = name.replace(" ", "_")
        theta23 = float(core.theta23_from_sin2_2theta23(q23, octant))
        _, max_value = run_grid(
            n_points=50,
            q13=q13,
            q23=q23,
            theta23=theta23,
            deltas=DELTAS,
            store_histories=False,
        )
        stress[clean_name] = {
            "q13_sin2_2theta13": q13,
            "q23_sin2_2theta23": q23,
            "octant": octant,
            "theta23_rad": theta23,
            "max_abs_diff_50x50": max_value,
            "passes_5e-4": bool(max_value <= THRESHOLD),
        }

    record = {
        "scope": (
            "Constant-density analytic Eqs. (9)-(16) vs independent 3x3 Hermitian "
            "diagonalization on a fixed benchmark grid; density eta(L) from Table IV "
            "interpolation is supplied identically to both calculations."
        ),
        "constants": {
            "phase_coeff": core.PHASE_COEFF,
            "matter_coeff": core.MATTER_COEFF,
            "dm21_eV2": core.DM21_EV2,
            "dm31_abs_eV2": core.DM31_ABS_EV2,
            "sin2_2theta12": core.SIN2_2THETA12,
        },
        "density_convention": (
            "eta(L) = 1.284400 for L <= 800 km; linear interpolation of Table IV "
            "nodes at 900..4000 km with node 800 km fixed at 1.284400; "
            "A = 1.52e-4 * eta * E_GeV. No extrapolation beyond 4000 km."
        ),
        "benchmark_grid": {
            "E_GeV": [0.5, 20.0],
            "L_km": [100.0, 4000.0],
            "spacing": "geometric (log10)",
            "n_E": 50,
            "n_L": 50,
            "n_points": 2500,
        },
        "benchmark_parameters": {
            "sin2_2theta13": 0.01,
            "sin2_2theta23": 1.0,
            "theta23_rad": theta23_benchmark,
            "deltas_rad": DELTAS,
            "orderings": ["NO (+1)", "IO (-1)"],
            "channels": ["P(nu_mu->nu_e)", "P(nubar_mu->nubar_e)"],
        },
        "threshold_abs_diff": THRESHOLD,
        "overall_max_abs_diff": primary_max,
        "pass": bool(primary_max <= THRESHOLD),
        "channels": primary_channels,
        "grid_refinement_max_abs_diff": refinement,
        "stress_sets_50x50": stress,
        "precheck_cross_check": precheck_cross_check(),
        "error_table_files": {
            "by_channel_delta": str(detailed_path.relative_to(ROOT)),
            "summary": str(summary_path.relative_to(ROOT)),
        },
    }
    output_path = RESULTS / "grid_validation.json"
    output_path.write_text(json.dumps(native(record), ensure_ascii=False, indent=2) + "\n")
    print("overall max abs diff:", primary_max)
    for label, entry in primary_channels.items():
        print(
            label,
            "max_abs=", entry["max_abs_diff"],
            "max_rel(P>=1e-3)=", entry["max_relative_error_P_exact_ge_1e-3"],
            "P@max=", entry["P_exact_at_max_abs"],
        )
    print("refinement:", refinement)
    print("precheck:", record["precheck_cross_check"])
    print("saved:", output_path, detailed_path, summary_path)
    return record


if __name__ == "__main__":
    result = main()
    if not result["pass"]:
        raise SystemExit("grid validation failed threshold")
