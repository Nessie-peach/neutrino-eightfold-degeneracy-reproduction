from __future__ import annotations

import numpy as np

from inversion import analytic_branch_roots, find_exact_roots_for_branch
from physics import (
    DEFAULT_Q_MAX,
    analytic_pair,
    angular_distance,
    branch_list,
    exact_pair,
    oscillation_phase,
    theta23_pair,
)


def count_exact_solutions(
    target_exact: tuple[float, float],
    L_km: float,
    E_GeV: float,
    eta: float,
    sin2_2theta23: float,
    *,
    q_lo: float = 0.0,
    q_hi: float = DEFAULT_Q_MAX,
    use_multistart: bool = True,
    multistart_n_q: int = 24,
    multistart_n_delta: int = 36,
    multistart_top_k: int = 8,
) -> dict:
    branches = branch_list(sin2_2theta23)
    per_branch = {}
    total = 0
    continuous = False
    max_residual = 0.0
    max_failed_seeds = 0
    failed_records = []
    for ordering, octant_label, theta23 in branches:
        key = f"{'NO' if ordering == 1 else 'IO'}_{octant_label}"
        result = find_exact_roots_for_branch(
            target_exact,
            L_km,
            E_GeV,
            eta,
            ordering,
            theta23,
            octant_label,
            q_lo=q_lo,
            q_hi=q_hi,
            use_analytic_seeds=True,
            use_multistart=use_multistart,
            multistart_n_q=multistart_n_q,
            multistart_n_delta=multistart_n_delta,
            multistart_top_k=multistart_top_k,
            dedup_tol_q=1e-6,
            dedup_tol_delta=1e-6,
        )
        solutions = [
            {
                "q": float(item["q"]),
                "delta_radians": float(item["delta_radians"]),
                "delta_over_pi": float(item["delta_radians"] / np.pi),
                "residual": float(item["residual"]),
                "seed_source": item["seed_source"],
            }
            for item in result["solutions"]
        ]
        count = len(solutions) if result["status"] == "discrete" else None
        if count is None:
            continuous = True
        else:
            total += count
        for item in solutions:
            max_residual = max(max_residual, item["residual"])
        max_failed_seeds = max(max_failed_seeds, len(result["failed_seeds"]))
        critical_failed = [
            item
            for item in result["failed_seeds"]
            if item["seed_source"] == "analytic_branch_inversion"
            or (item["interior"] and item["residual"] < 1e-6)
        ]
        if critical_failed:
            failed_records.append({"branch": key, "failed_seeds": critical_failed})
        rejected = []
        analytic_info = result.get("analytic_info")
        if analytic_info is not None:
            rejected = analytic_info.get("rejected", [])
        per_branch[key] = {
            "ordering": int(ordering),
            "ordering_label": "NO" if ordering == 1 else "IO",
            "octant": octant_label,
            "theta23_radians": float(theta23),
            "status": result["status"],
            "count": count,
            "solutions": solutions,
            "analytic_rejected_candidates": rejected,
            "analytic_raw_root_count": None if analytic_info is None else analytic_info.get("raw_algebraic_root_count"),
            "analytic_matrix_rank": None if analytic_info is None else analytic_info.get("matrix_rank"),
            "analytic_seed_count": int(result["seed_counts"].get("analytic", 0)),
            "grid_seed_count": int(result["seed_counts"].get("grid", 0)),
            "failed_seed_count": len(result["failed_seeds"]),
            "critical_failed_seed_count": len(critical_failed),
            "merged_duplicate_count": len(result["merged_duplicates"]),
        }
    return {
        "total_distinct_solutions": total,
        "has_continuous_branch": continuous,
        "per_branch": per_branch,
        "max_exact_residual": max_residual,
        "max_failed_seed_count_per_branch": max_failed_seeds,
        "failed_seed_branches": failed_records,
    }


def count_approximate_solutions(
    target_approx: tuple[float, float],
    L_km: float,
    E_GeV: float,
    eta: float,
    sin2_2theta23: float,
    *,
    q_lo: float = 0.0,
    q_hi: float = DEFAULT_Q_MAX,
) -> dict:
    branches = branch_list(sin2_2theta23)
    per_branch = {}
    total = 0
    continuous = False
    max_residual = 0.0
    for ordering, octant_label, theta23 in branches:
        key = f"{'NO' if ordering == 1 else 'IO'}_{octant_label}"
        result = analytic_branch_roots(
            target_approx,
            L_km,
            E_GeV,
            eta,
            ordering,
            theta23,
            q_lo=q_lo,
            q_hi=q_hi,
        )
        solutions = [
            {
                "q": float(item["q"]),
                "delta_radians": float(item["delta_radians"]),
                "delta_over_pi": float(item["delta_radians"] / np.pi),
                "residual": float(item["residual"]),
            }
            for item in result["solutions"]
        ]
        count = len(solutions) if result["status"] == "discrete" else None
        if count is None:
            continuous = True
        else:
            total += count
        for item in solutions:
            max_residual = max(max_residual, item["residual"])
        per_branch[key] = {
            "ordering": int(ordering),
            "ordering_label": "NO" if ordering == 1 else "IO",
            "octant": octant_label,
            "theta23_radians": float(theta23),
            "status": result["status"],
            "count": count,
            "solutions": solutions,
            "rejected": result.get("rejected", []),
            "raw_algebraic_root_count": result.get("raw_algebraic_root_count"),
            "matrix_rank": result.get("matrix_rank"),
        }
    return {
        "total_distinct_solutions": total,
        "has_continuous_branch": continuous,
        "per_branch": per_branch,
        "max_analytic_residual": max_residual,
    }


def _point(label: str, L_km: float, E_GeV: float, eta: float, sin2_2theta23: float, q_true: float, delta_true: float) -> dict:
    return {
        "label": label,
        "L_km": float(L_km),
        "E_GeV": float(E_GeV),
        "eta": float(eta),
        "sin2_2theta23": float(sin2_2theta23),
        "q_true": float(q_true),
        "delta_true_radians": float(delta_true),
    }


def scan_definitions() -> list[dict]:
    scans = []
    base = dict(L_km=300.0, E_GeV=1.0, eta=1.2844, sin2_2theta23=0.9, q_true=0.01, delta_true=0.0)
    scans.append(
        {
            "name": "truth_cp_phase",
            "description": "Baseline-B benchmark (L=300 km, E=1 GeV, eta=1.2844, sin^2 2theta23=0.9, q_true=0.01, truth NO lower octant) with truth delta scanned over 24 values in [0,2pi).",
            "points": [
                _point(f"delta_true={k}/12 pi", **{**base, "delta_true": k * np.pi / 12.0})
                for k in range(24)
            ],
        }
    )
    scans.append(
        {
            "name": "truth_q13",
            "description": "Baseline-B benchmark with delta_true=0 and truth q=sin^2 2theta13 scanned over 10 values.",
            "points": [
                _point(f"q_true={q_value:g}", **{**base, "q_true": q_value})
                for q_value in [0.002, 0.003, 0.005, 0.008, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08]
            ],
        }
    )
    scans.append(
        {
            "name": "sin2_2theta23_octant_merger",
            "description": "Baseline-B benchmark with delta_true=0, q_true=0.01 and sin^2 2theta23 scanned from 0.8 to 1.0; at 1.0 the two octant branches merge.",
            "points": [
                _point(f"sin2_2theta23={s_value:g}", **{**base, "sin2_2theta23": s_value})
                for s_value in [0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
            ],
        }
    )
    scans.append(
        {
            "name": "baseline_phase",
            "description": "Baseline-B oscillation parameters and E=1 GeV with eta fixed at the Table IV 0-800 km value 1.2844 and L scanned over 100-800 km; scans the phase Delta at fixed density.",
            "points": [
                _point(f"L={L_value:g} km", **{**base, "L_km": L_value})
                for L_value in [100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0]
            ],
        }
    )
    scans.append(
        {
            "name": "energy_at_L300",
            "description": "Baseline-B oscillation parameters at L=300 km with eta=1.2844 and E scanned over 0.5-3 GeV.",
            "points": [
                _point(f"E={E_value:g} GeV", **{**base, "E_GeV": E_value})
                for E_value in [0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0]
            ],
        }
    )
    return scans


def run_scans() -> dict:
    scan_results = []
    for scan in scan_definitions():
        records = []
        histogram = {}
        continuous_points = []
        max_total = -1
        min_total = None
        max_exact_residual = 0.0
        max_approx_residual = 0.0
        approximate_mismatch = []
        failed_seed_points = []
        for point in scan["points"]:
            L_km = point["L_km"]
            E_GeV = point["E_GeV"]
            eta = point["eta"]
            sin2_2theta23 = point["sin2_2theta23"]
            q_true = point["q_true"]
            delta_true = point["delta_true_radians"]
            theta23_lower = theta23_pair(sin2_2theta23)[0]
            truth_approx = analytic_pair(L_km, E_GeV, eta, q_true, delta_true, 1, theta23_lower)
            truth_exact = exact_pair(L_km, E_GeV, eta, q_true, delta_true, 1, theta23_lower)
            exact_result = count_exact_solutions(truth_exact, L_km, E_GeV, eta, sin2_2theta23)
            approx_result = count_approximate_solutions(truth_approx, L_km, E_GeV, eta, sin2_2theta23)
            total_exact = exact_result["total_distinct_solutions"]
            total_approx = approx_result["total_distinct_solutions"]
            truth_key = "NO_maximal" if abs(sin2_2theta23 - 1.0) < 1e-12 else "NO_lower"
            truth_branch = exact_result["per_branch"][truth_key]
            truth_root_found = any(
                abs(item["q"] - q_true) < 1e-5
                and angular_distance(item["delta_radians"], delta_true) < 1e-5
                for item in truth_branch["solutions"]
            )
            if not truth_root_found:
                raise RuntimeError(
                    f"truth root not recovered at {scan['name']} {point['label']}: {truth_branch}"
                )
            if not exact_result["has_continuous_branch"]:
                assert total_exact <= 8, f"more than 8 exact solutions at {scan['name']} {point['label']}"
            if exact_result["has_continuous_branch"] or approx_result["has_continuous_branch"]:
                continuous_points.append(point["label"])
            else:
                max_total = max(max_total, total_exact)
                min_total = total_exact if min_total is None else min(min_total, total_exact)
            if total_exact != total_approx and not (
                exact_result["has_continuous_branch"] or approx_result["has_continuous_branch"]
            ):
                approximate_mismatch.append(
                    {"label": point["label"], "exact_total": total_exact, "approximate_total": total_approx}
                )
            max_exact_residual = max(max_exact_residual, exact_result["max_exact_residual"])
            max_approx_residual = max(max_approx_residual, approx_result["max_analytic_residual"])
            if exact_result["failed_seed_branches"]:
                failed_seed_points.append({"label": point["label"], "failed": exact_result["failed_seed_branches"]})
            histogram[str(total_exact)] = histogram.get(str(total_exact), 0) + 1
            records.append(
                {
                    "label": point["label"],
                    "parameters": {
                        **point,
                        "theta23_lower_radians": float(theta23_lower),
                        "delta_phase_radians": float(oscillation_phase(L_km, E_GeV)),
                    },
                    "truth_probabilities_analytic": [float(truth_approx[0]), float(truth_approx[1])],
                    "truth_probabilities_exact": [float(truth_exact[0]), float(truth_exact[1])],
                    "exact_total_distinct_solutions": total_exact,
                    "truth_root_recovered": bool(truth_root_found),
                    "exact_has_continuous_branch": exact_result["has_continuous_branch"],
                    "exact_per_branch": exact_result["per_branch"],
                    "exact_max_residual": exact_result["max_exact_residual"],
                    "exact_failed_seed_branches": exact_result["failed_seed_branches"],
                    "approximate_total_distinct_solutions": total_approx,
                    "approximate_has_continuous_branch": approx_result["has_continuous_branch"],
                    "approximate_per_branch": approx_result["per_branch"],
                    "approximate_max_residual": approx_result["max_analytic_residual"],
                }
            )
        below_max = [
            {
                "label": item["label"],
                "total": item["exact_total_distinct_solutions"],
                "per_branch_counts": {
                    key: value["count"] for key, value in item["exact_per_branch"].items()
                },
            }
            for item in records
            if item["exact_total_distinct_solutions"] < max_total
            and not item["exact_has_continuous_branch"]
        ]
        scan_results.append(
            {
                "name": scan["name"],
                "description": scan["description"],
                "point_count": len(records),
                "max_total_distinct_solutions": max_total,
                "min_total_distinct_solutions": min_total,
                "total_histogram": histogram,
                "points_below_max": below_max,
                "continuous_points": continuous_points,
                "approximate_count_mismatches": approximate_mismatch,
                "max_exact_residual": max_exact_residual,
                "max_analytic_residual": max_approx_residual,
                "failed_seed_points": failed_seed_points,
                "points": records,
            }
        )
    overall_histogram = {}
    overall_max = -1
    total_points = 0
    for scan_result in scan_results:
        total_points += scan_result["point_count"]
        overall_max = max(overall_max, scan_result["max_total_distinct_solutions"])
        for key, value in scan_result["total_histogram"].items():
            overall_histogram[key] = overall_histogram.get(key, 0) + value
    return {
        "scope": "Historical constant-density model with 1.27 and 1.52e-4 constants; targets are exact-diagonalization probabilities at each truth point; exact solutions refined against exact target after analytic branch-inversion seeds; q domain 0<q<0.1; dedup within branch at |Delta q|<=1e-6 and circular |Delta delta|<=1e-6.",
        "overall_point_count": total_points,
        "overall_max_distinct_solutions": overall_max,
        "overall_total_histogram": overall_histogram,
        "scans": scan_results,
    }
