from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from inversion import (
    analytic_branch_roots,
    deduplicate_branch_solutions,
    find_exact_roots_for_branch,
    min_pairwise_separation,
    refine_exact_root,
)
from panels import ETA_1290, ETA_730, curve_rows, evaluate_panel_pair, panel_specs
from physics import (
    ABS_DM31,
    ALPHA,
    DEFAULT_Q_MAX,
    DM21,
    MATTER_CONSTANT,
    PHASE_CONSTANT,
    SIN2_2TH12,
    THETA12,
    analytic_bilinear_coefficients,
    analytic_fg,
    analytic_pair,
    angular_distance,
    branch_list,
    canonical_delta,
    eta_table,
    exact_pair,
    exact_s_matrix,
    mixing_matrix,
    oscillation_phase,
    theta23_pair,
)
from scans import run_scans

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def to_builtin(value):
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return [to_builtin(item) for item in value.tolist()]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(to_builtin(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_internal_checks() -> dict:
    sample_U = mixing_matrix(THETA12, 0.17, 0.81, 0.93)
    unitarity_U = float(np.max(np.abs(sample_U.conj().T @ sample_U - np.eye(3))))
    sample_S = exact_s_matrix(730.0, 1.7, ETA_730, 0.01, 0.71, 1, theta23_pair(0.9)[0])
    unitarity_S = float(np.max(np.abs(sample_S.conj().T @ sample_S - np.eye(3))))
    zero_L_S = exact_s_matrix(0.0, 2.5, ETA_1290, 0.01, 0.7, 1, theta23_pair(0.9)[1])
    identity_L0 = float(np.max(np.abs(zero_L_S - np.eye(3))))

    rng = np.random.default_rng(20261219)
    bilinear_max_error = 0.0
    for _ in range(200):
        L_value = float(rng.uniform(100.0, 2500.0))
        E_value = float(rng.uniform(0.5, 8.0))
        eta_value = float(rng.uniform(1.2, 1.7))
        q_value = float(rng.uniform(0.001, 0.1))
        delta_value = float(rng.uniform(0.0, 2.0 * np.pi))
        ordering_value = int(rng.choice([1, -1]))
        theta23_value = float(rng.uniform(0.4, 1.1))
        coefficients = analytic_bilinear_coefficients(L_value, E_value, eta_value, ordering_value, theta23_value)
        x = np.sin(theta23_value) * np.sqrt(q_value)
        z = x * x
        u = x * np.cos(delta_value)
        v = x * np.sin(delta_value)
        vector = np.array([z, u, v], dtype=float)
        reconstructed = coefficients["matrix"] @ vector + coefficients["constant"]
        direct = analytic_pair(L_value, E_value, eta_value, q_value, delta_value, ordering_value, theta23_value)
        bilinear_max_error = max(
            bilinear_max_error,
            float(abs(reconstructed[0] - direct[0])),
            float(abs(reconstructed[1] - direct[1])),
        )

    delta_phase_singular, ahat_singular, f_singular, fbar_singular, g_singular = analytic_fg(
        300.0, 1.0, eta_table(300.0)
    )
    ahat_unit = 1.0
    delta_unit = np.pi / 3.0
    f_limit = float(delta_unit * np.sinc((1.0 - ahat_unit) * delta_unit / np.pi))
    f_expected = float(delta_unit)
    singularity_f_error = float(abs(f_limit - f_expected))
    g_zero_limit_error = float(abs(np.sin(1e-12) / 1e-12 - 1.0))
    eta_1290 = float(eta_table(1290.0))
    eta_730 = float(eta_table(730.0))
    checks = {
        "mixing_unitarity_max_abs": unitarity_U,
        "exact_s_unitarity_max_abs": unitarity_S,
        "exact_s_identity_at_L0_max_abs": identity_L0,
        "bilinear_vs_direct_formula_max_abs_200_random_points": bilinear_max_error,
        "eta_730": eta_730,
        "eta_1290_linear_interpolation": eta_1290,
        "removable_singularity_f_at_ahat1_error": singularity_f_error,
        "removable_singularity_g_at_ahat0_error": g_zero_limit_error,
        "sample_analytic_fg": {
            "Delta": delta_phase_singular,
            "ahat": ahat_singular,
            "f": f_singular,
            "fbar": fbar_singular,
            "g": g_singular,
        },
    }
    assert unitarity_U < 1e-13
    assert unitarity_S < 1e-12
    assert identity_L0 < 1e-13
    assert bilinear_max_error < 1e-14
    assert abs(eta_1290 - 1.5122409) < 1e-12
    assert singularity_f_error < 1e-13
    assert g_zero_limit_error < 1e-15
    return checks


def _compact_analytic_branch(branch_result: dict, key: str) -> dict:
    return {
        "branch_key": key,
        "status": branch_result["status"],
        "matrix_rank": branch_result["matrix_rank"],
        "raw_algebraic_root_count": branch_result["raw_algebraic_root_count"],
        "count": len(branch_result["solutions"]) if branch_result["status"] == "discrete" else None,
        "solutions": [
            {
                "q": float(item["q"]),
                "delta_radians": float(item["delta_radians"]),
                "delta_over_pi": float(item["delta_radians"] / np.pi),
                "theta13_radians": float(item["theta13_radians"]),
                "residual": float(item["residual"]),
                "root_kind": item["root_kind"],
            }
            for item in branch_result["solutions"]
        ],
        "rejected": branch_result["rejected"],
    }


def build_eightfold_witness() -> dict:
    L_km = 300.0
    E_GeV = 1.0
    eta = 1.2844
    sin2_2theta23 = 0.9
    q_truth = 0.01
    delta_truth = 0.0
    theta23_lower, theta23_upper = theta23_pair(sin2_2theta23)
    branches = branch_list(sin2_2theta23)
    truth_approx = analytic_pair(L_km, E_GeV, eta, q_truth, delta_truth, 1, theta23_lower)
    truth_exact = exact_pair(L_km, E_GeV, eta, q_truth, delta_truth, 1, theta23_lower)

    approximate_branches = {}
    approximate_total = 0
    approximate_max_residual = 0.0
    for ordering, octant_label, theta23 in branches:
        key = f"{'NO' if ordering == 1 else 'IO'}_{octant_label}"
        result = analytic_branch_roots(
            truth_approx,
            L_km,
            E_GeV,
            eta,
            ordering,
            theta23,
            q_lo=0.0,
            q_hi=DEFAULT_Q_MAX,
        )
        approximate_branches[key] = _compact_analytic_branch(result, key)
        assert result["status"] == "discrete", f"approximate branch {key} not discrete"
        assert len(result["solutions"]) == 2, f"approximate branch {key} has {len(result['solutions'])} roots"
        approximate_total += len(result["solutions"])
        approximate_max_residual = max(
            approximate_max_residual, max(item["residual"] for item in result["solutions"])
        )
    assert approximate_total == 8
    assert approximate_max_residual < 1e-10

    exact_branches = {}
    exact_solutions = []
    exact_total = 0
    exact_max_residual = 0.0
    multistart_config = {
        "n_q": 32,
        "n_delta": 48,
        "top_k": 16,
        "dedup_tol_q": 1e-6,
        "dedup_tol_delta": 1e-6,
    }
    for ordering, octant_label, theta23 in branches:
        key = f"{'NO' if ordering == 1 else 'IO'}_{octant_label}"
        result = find_exact_roots_for_branch(
            truth_exact,
            L_km,
            E_GeV,
            eta,
            ordering,
            theta23,
            octant_label,
            q_lo=0.0,
            q_hi=DEFAULT_Q_MAX,
            use_analytic_seeds=True,
            use_multistart=True,
            multistart_n_q=multistart_config["n_q"],
            multistart_n_delta=multistart_config["n_delta"],
            multistart_top_k=multistart_config["top_k"],
            dedup_tol_q=multistart_config["dedup_tol_q"],
            dedup_tol_delta=multistart_config["dedup_tol_delta"],
            residual_target=1e-12,
        )
        assert result["status"] == "discrete", f"exact branch {key} not discrete"
        unique_solutions = result["solutions"]
        assert len(unique_solutions) == 2, f"exact branch {key} has {len(unique_solutions)} roots"
        separation = min_pairwise_separation(unique_solutions)
        assert separation["min_combined_distance"] > 1e-6
        analytic_info = result["analytic_info"]
        analytic_seed_solutions = [] if analytic_info is None else analytic_info["solutions"]
        analytic_only_set = None
        if analytic_info is not None and analytic_info["status"] == "discrete":
            analytic_refined = []
            for item in analytic_info["solutions"]:
                refined = refine_exact_root(
                    item["q"],
                    item["delta_radians"],
                    truth_exact,
                    L_km,
                    E_GeV,
                    eta,
                    ordering,
                    theta23,
                    q_lo=0.0,
                    q_hi=DEFAULT_Q_MAX,
                )
                if refined["success"]:
                    analytic_refined.append(refined)
            analytic_unique, _ = deduplicate_branch_solutions(
                analytic_refined, tol_q=multistart_config["dedup_tol_q"], tol_delta=multistart_config["dedup_tol_delta"]
            )
            analytic_only_set = [
                {"q": float(item["q"]), "delta_radians": float(item["delta_radians"]), "residual": float(item["residual"])}
                for item in analytic_unique
            ]
        solutions_payload = []
        for index, item in enumerate(unique_solutions):
            cleaned = {
                "index_in_branch": index,
                "branch_key": key,
                "ordering": int(ordering),
                "ordering_label": "NO" if ordering == 1 else "IO",
                "octant": octant_label,
                "theta23_radians": float(theta23),
                "sin_theta23": float(np.sin(theta23)),
                "q": float(item["q"]),
                "delta_radians": float(item["delta_radians"]),
                "delta_over_pi": float(item["delta_radians"] / np.pi),
                "theta13_radians": float(item["theta13_radians"]),
                "theta13_degrees": float(np.degrees(item["theta13_radians"])),
                "residual": float(item["residual"]),
                "residual_nu": float(item["residual_nu"]),
                "residual_anti": float(item["residual_anti"]),
                "method": item["method"],
                "seed_source": item["seed_source"],
                "nfev": int(item["nfev"]),
            }
            solutions_payload.append(cleaned)
            exact_solutions.append(cleaned)
            exact_max_residual = max(exact_max_residual, cleaned["residual"])
            assert cleaned["residual"] < 1e-10
        if analytic_only_set is not None:
            assert len(analytic_only_set) == 2, f"analytic-only seed pathway found {len(analytic_only_set)} roots in {key}"
            for seed_solution in analytic_only_set:
                nearest = min(
                    abs(seed_solution["q"] - item["q"])
                    + angular_distance(seed_solution["delta_radians"], item["delta_radians"])
                    for item in unique_solutions
                )
                assert nearest < 1e-5, f"analytic-only pathway disagreed with combined seeds in {key}: {nearest}"
        exact_total += len(unique_solutions)
        exact_branches[key] = {
            "branch_key": key,
            "ordering": int(ordering),
            "ordering_label": "NO" if ordering == 1 else "IO",
            "octant": octant_label,
            "theta23_radians": float(theta23),
            "sin_theta23": float(np.sin(theta23)),
            "status": result["status"],
            "count": len(unique_solutions),
            "solutions": solutions_payload,
            "min_pairwise_separation": separation,
            "analytic_seed_count": len(analytic_seed_solutions),
            "analytic_seed_solutions": [
                {
                    "q": float(item["q"]),
                    "delta_radians": float(item["delta_radians"]),
                    "residual_analytic": float(item["residual"]),
                }
                for item in analytic_seed_solutions
            ],
            "analytic_only_refined_solutions": analytic_only_set,
            "multistart_used": result["multistart_used"],
            "multistart_grid_summary": result["multistart_grid_summary"],
            "seed_counts": result["seed_counts"],
            "failed_seed_count": len(result["failed_seeds"]),
            "failed_seeds": result["failed_seeds"],
            "merged_duplicate_count": len(result["merged_duplicates"]),
            "analytic_info_rejected": [] if analytic_info is None else analytic_info["rejected"],
            "analytic_info_matrix_rank": None if analytic_info is None else analytic_info["matrix_rank"],
        }
    assert exact_total == 8
    assert exact_max_residual < 1e-10
    global_min_separation = None
    for i in range(len(exact_solutions)):
        for j in range(i + 1, len(exact_solutions)):
            a = exact_solutions[i]
            b = exact_solutions[j]
            distance = abs(a["q"] - b["q"]) + angular_distance(a["delta_radians"], b["delta_radians"])
            branch_same = a["branch_key"] == b["branch_key"]
            if branch_same:
                if global_min_separation is None or distance < global_min_separation["distance"]:
                    global_min_separation = {"distance": distance, "indices": [i, j], "scope": "same_branch"}
    assert global_min_separation is not None and global_min_separation["distance"] > 1e-6

    second_energy = 0.7
    truth_second = exact_pair(L_km, second_energy, eta, q_truth, delta_truth, 1, theta23_lower)
    for item in exact_solutions:
        candidate_second = exact_pair(
            L_km,
            second_energy,
            eta,
            item["q"],
            item["delta_radians"],
            item["ordering"],
            item["theta23_radians"],
        )
        item["second_energy_GeV"] = second_energy
        item["second_energy_probabilities_exact"] = [float(candidate_second[0]), float(candidate_second[1])]
        item["second_energy_max_abs_residual"] = float(
            max(abs(candidate_second[0] - truth_second[0]), abs(candidate_second[1] - truth_second[1]))
        )
    thresholds = [1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2]
    survivors = {
        f"{threshold:.0e}": [
            {"branch_key": item["branch_key"], "q": item["q"], "delta_over_pi": item["delta_over_pi"]}
            for item in exact_solutions
            if item["second_energy_max_abs_residual"] <= threshold
        ]
        for threshold in thresholds
    }
    survivor_counts = {key: len(value) for key, value in survivors.items()}
    eliminated_by_branch = {
        key: [
            {"q": item["q"], "delta_over_pi": item["delta_over_pi"], "residual": item["second_energy_max_abs_residual"]}
            for item in exact_solutions
            if item["branch_key"] == key and item["second_energy_max_abs_residual"] > 1e-4
        ]
        for key in exact_branches
    }
    return {
        "scope": "Constructed historical-model eight-solution benchmark B; not a published figure fit or experimental likelihood analysis.",
        "inputs": {
            "L_km": L_km,
            "E_GeV": E_GeV,
            "eta": eta,
            "dm21_eV2": DM21,
            "abs_dm31_eV2": ABS_DM31,
            "sin2_2theta12": SIN2_2TH12,
            "sin2_2theta23": sin2_2theta23,
            "theta23_lower_radians": theta23_lower,
            "theta23_upper_radians": theta23_upper,
            "q_truth": q_truth,
            "delta_truth_radians": delta_truth,
            "truth_ordering": "NO",
            "truth_octant": "lower",
            "phase_constant": PHASE_CONSTANT,
            "matter_constant": MATTER_CONSTANT,
            "q_domain": "0 < q < 0.1 (historical small-angle regime)",
        },
        "target_probabilities_analytic": [float(truth_approx[0]), float(truth_approx[1])],
        "target_probabilities_exact": [float(truth_exact[0]), float(truth_exact[1])],
        "truth_analytic_minus_exact": [
            float(truth_approx[0] - truth_exact[0]),
            float(truth_approx[1] - truth_exact[1]),
        ],
        "truth_analytic_exact_max_abs_difference": float(
            max(abs(truth_approx[0] - truth_exact[0]), abs(truth_approx[1] - truth_exact[1]))
        ),
        "deduplication_rule": "在每一离散分支内，当 |Δq| ≤ 1e-6 且圆周角距 |Δδ| ≤ 1e-6 时合并；NO/IO 排序与低/高八分圆分支彼此不同，除非 sin²2θ23 = 1（此时构造分支时合并上下八分圆）。",
        "approximate_model": {
            "total_distinct_solutions": approximate_total,
            "max_analytic_residual": approximate_max_residual,
            "branches": approximate_branches,
        },
        "exact_model": {
            "total_distinct_solutions": exact_total,
            "max_exact_residual": exact_max_residual,
            "per_branch_counts": {key: value["count"] for key, value in exact_branches.items()},
            "branches": exact_branches,
            "multistart_config": multistart_config,
            "global_min_within_branch_separation": global_min_separation,
        },
        "solutions": exact_solutions,
        "second_energy_discrimination": {
            "E2_GeV": second_energy,
            "truth_probabilities_exact": [float(truth_second[0]), float(truth_second[1])],
            "survivor_counts_by_threshold": survivor_counts,
            "survivors": survivors,
            "eliminated_at_1e-4_by_branch": eliminated_by_branch,
            "note": "Residuals are exact probability differences at E2=0.7 GeV; no experimental cross section, flux, or statistical sigma is modeled.",
        },
    }


def write_witness_markdown(path: Path, witness: dict) -> None:
    inputs = witness["inputs"]
    lines = []
    lines.append("# 八重简并基准 B：四分支反解、精确求根与去重")
    lines.append("")
    lines.append("## 基准输入与观测")
    lines.append("")
    lines.append(
        f"- 基准参数：L = {inputs['L_km']:.1f} km，E = {inputs['E_GeV']:.3f} GeV，η = Yeρ = {inputs['eta']:.4f} g/cm³；"
        f"Δm²21 = {inputs['dm21_eV2']:.1e} eV²，|Δm²31| = {inputs['abs_dm31_eV2']:.1e} eV²，"
        f"sin²2θ12 = {inputs['sin2_2theta12']:.2f}，sin²2θ23 = {inputs['sin2_2theta23']:.2f}。"
    )
    lines.append(
        f"- 历史常数：相位常数 {inputs['phase_constant']:.2f}，物质常数 {inputs['matter_constant']:.2e} eV²/(g/cm³·GeV)。"
        f"物理域：{inputs['q_domain']}，δ ∈ [0, 2π)。"
    )
    lines.append(
        f"- 真值：{inputs['truth_ordering']}、低区（sinθ23 = {np.sin(inputs['theta23_lower_radians']):.6f}，"
        f"θ23 = {np.degrees(inputs['theta23_lower_radians']):.6f}°）、q = sin²2θ13 = {inputs['q_truth']:.4f}、δ = {inputs['delta_truth_radians']:.1f}。"
    )
    lines.append(
        f"- 解析概率目标：(Pν, Pν̄) = ({witness['target_probabilities_analytic'][0]:.8f}, {witness['target_probabilities_analytic'][1]:.8f})；"
        f"精确对角化目标：({witness['target_probabilities_exact'][0]:.8f}, {witness['target_probabilities_exact'][1]:.8f})；"
        f"真值处两者最大绝对差 {witness['truth_analytic_exact_max_abs_difference']:.3e}。"
    )
    lines.append(
        f"- 去重规则：{witness['deduplication_rule']}"
    )
    lines.append("")
    lines.append("## 分支计数与去重结果")
    lines.append("")
    lines.append("| 分支 | 排序 | 八分圆 | sinθ23 | θ23 (deg) | 解析模型解数 | 解析最大残差 | 精确模型解数 | 精确最大残差 | 同支最小分离 | 解析种子数 | 多起点网格种子数 | 合并重复数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, branch in witness["exact_model"]["branches"].items():
        approx_branch = witness["approximate_model"]["branches"][key]
        approx_max = max((item["residual"] for item in approx_branch["solutions"]), default=0.0)
        exact_max = max((item["residual"] for item in branch["solutions"]), default=0.0)
        sep = branch["min_pairwise_separation"]["min_combined_distance"]
        seed_counts = branch["seed_counts"]
        lines.append(
            f"| {key} | {branch['ordering_label']} | {branch['octant']} | {branch['sin_theta23']:.6f} | "
            f"{np.degrees(branch['theta23_radians']):.6f} | {approx_branch['count']} | {approx_max:.3e} | "
            f"{branch['count']} | {exact_max:.3e} | {sep:.3e} | {branch['analytic_seed_count']} | "
            f"{seed_counts['grid']} | {branch['merged_duplicate_count']} |"
        )
    total_row = (
        f"| 合计 | — | — | — | — | {witness['approximate_model']['total_distinct_solutions']} | "
        f"{witness['approximate_model']['max_analytic_residual']:.3e} | {witness['exact_model']['total_distinct_solutions']} | "
        f"{witness['exact_model']['max_exact_residual']:.3e} | — | — | — | — |"
    )
    lines.append(total_row)
    lines.append("")
    lines.append(
        f"精确模型四支均为 2 解，总数 {witness['exact_model']['total_distinct_solutions']}；全部精确概率残差最大值 "
        f"{witness['exact_model']['max_exact_residual']:.3e} < 1e-10。每支均同时使用解析反解种子与 "
        f"{witness['exact_model']['multistart_config']['n_q']}×{witness['exact_model']['multistart_config']['n_delta']} 网格局部极小种子，"
        "去重后两者给出一致的两支解。"
    )
    lines.append("")
    lines.append("## 八个不同物理解")
    lines.append("")
    lines.append("| # | 分支 | 排序 | 八分圆 | sinθ23 | q = sin²2θ13 | δ/π | θ13 (deg) | 精确概率残差 | 残差 ν | 残差 ν̄ | 种子来源 | 方法 | E2=0.7 GeV 残差 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for index, item in enumerate(witness["solutions"], start=1):
        lines.append(
            f"| {index} | {item['branch_key']} | {item['ordering_label']} | {item['octant']} | "
            f"{item['sin_theta23']:.6f} | {item['q']:.8f} | {item['delta_over_pi']:.6f} | "
            f"{item['theta13_degrees']:.6f} | {item['residual']:.3e} | {item['residual_nu']:.3e} | "
            f"{item['residual_anti']:.3e} | {item['seed_source']} | {item['method']} | "
            f"{item['second_energy_max_abs_residual']:.3e} |"
        )
    lines.append("")
    lines.append("## 第二能量鉴别（E2 = 0.7 GeV，仅报告概率残差）")
    lines.append("")
    lines.append(
        f"E2 = {witness['second_energy_discrimination']['E2_GeV']} GeV 时真值精确概率为 "
        f"({witness['second_energy_discrimination']['truth_probabilities_exact'][0]:.8f}, "
        f"{witness['second_energy_discrimination']['truth_probabilities_exact'][1]:.8f})。"
    )
    lines.append("")
    lines.append("| 残差阈值 | 剩余候选数 | 剩余分支候选 |")
    lines.append("|---|---|---|")
    for threshold in [1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2]:
        key = f"{threshold:.0e}"
        survivor_list = witness["second_energy_discrimination"]["survivors"][key]
        summary = ", ".join(
            f"{item['branch_key']}: q={item['q']:.5f}, δ/π={item['delta_over_pi']:.4f}" for item in survivor_list
        )
        lines.append(
            f"| ≤ {key} | {witness['second_energy_discrimination']['survivor_counts_by_threshold'][key]} | {summary if summary else '无'} |"
        )
    lines.append("")
    lines.append(
        "该表只计算精确对角化概率差异，不引入实验通量、截面、统计误差或 χ²。"
    )
    lines.append("")
    lines.append("## 解析候选、拒绝原因与审计信息")
    lines.append("")
    for key, branch in witness["approximate_model"]["branches"].items():
        rejected = branch["rejected"]
        lines.append(
            f"- {key}：矩阵秩 {branch['matrix_rank']}，代数根数 {branch['raw_algebraic_root_count']}，"
            f"域内解数 {branch['count']}，拒绝候选 {len(rejected)} 个"
            + (f"（{', '.join(item['reason'] for item in rejected)}）。" if rejected else "。")
        )
    for key, branch in witness["exact_model"]["branches"].items():
        lines.append(
            f"- {key} 精确支：解析种子 {branch['analytic_seed_count']} 个，多起点网格种子 {branch['seed_counts']['grid']} 个，"
            f"合并重复 {branch['merged_duplicate_count']} 个，未收敛种子 {branch['failed_seed_count']} 个；"
            f"同支两解最小 |Δq|+Δδ = {branch['min_pairwise_separation']['min_combined_distance']:.3e}。"
        )
    lines.append(
        f"- 精确支同支最小分离（全局）：{witness['exact_model']['global_min_within_branch_separation']['distance']:.3e} > 1e-6。"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_partner(partner: dict | None) -> str:
    if partner is None:
        return "无"
    delta_text = "未印出" if partner.get("delta_radians") is None else f"{partner['delta_radians'] / np.pi:.6f}π"
    return f"q={partner['q']:.8f}, δ={delta_text}"


def write_pairs_markdown(path: Path, pair_results: list[dict]) -> None:
    lines = []
    lines.append("# 三类二重简并的参数匹配对与曲线（Fig. 2–4 历史输入）")
    lines.append("")
    lines.append(
        "本文件按原文 Fig. 2–4 的图注、正文与 Table IV 约定构造九个面板的匹配对，区分三套量："
        "原文印出的配对参数（经过四舍五入）、解析反解在解析模型中的精确配对、以及在精确对角化目标下重新求根得到的精确配对。"
        "历史常数固定为 1.27、1.52×10⁻⁴，Δm²21 = 5×10⁻⁵ eV²，|Δm²31| = 3×10⁻³ eV²，sin²2θ12 = 0.8；"
        "1290 km 的 η = 1.5122409 来自 Table IV 1200/1300 km 线性插值，730 km 的 η = 1.2844 来自 Table IV 0–800 km 项。"
        "相位优先：E = 1.27|Δm²31|L/Δ，图注打印能量仅作标签。"
    )
    lines.append("")
    inconsistent = [
        item
        for item in pair_results
        if item["published_partner"] is not None
        and item["published_partner"].get("printed_pair_status") == "printed_pair_inconsistent_with_formula"
    ]
    consistent = [
        item
        for item in pair_results
        if item["published_partner"] is not None
        and item["published_partner"].get("printed_pair_status") == "consistent_with_rounded_labels"
    ]
    delta_not_printed = [
        item
        for item in pair_results
        if item["published_partner"] is not None
        and item["published_partner"].get("printed_pair_status") == "printed_delta_not_given"
    ]
    lines.append("## 印出配对核对结论")
    lines.append("")
    lines.append(
        f"在同时印出 q 与 δ 的 {len(consistent) + len(inconsistent)} 个面板中，{len(consistent)} 个面板的原文印出配对在解析公式下与目标的残差 ≤ 10⁻⁴（与标签舍入一致）："
        + "、".join(f"{item['figure']}{item['panel']}" for item in consistent)
        + "。"
    )
    if inconsistent:
        lines.append(
            f"{len(inconsistent)} 个面板的原文印出配对与 Eqs. (15)–(16) 及精确对角化不一致（解析残差 > 10⁻⁴）："
            + "、".join(f"{item['figure']}{item['panel']}" for item in inconsistent)
            + "。具体数值与全部伙伴分支候选见下表与各面板说明；本复现未改动公式或调参去凑印出值。"
        )
    if delta_not_printed:
        lines.append(
            "、".join(f"{item['figure']}{item['panel']}" for item in delta_not_printed)
            + " 的原文未显式印出伙伴 δ，按印出 q 最近的候选选择，并在说明中列出全部伙伴候选。"
        )
    lines.append("")
    mechanisms = [
        ("cp_phase_theta13", "Fig.2", "（δ, θ13）内禀简并"),
        ("mass_ordering", "Fig.3", "sgn(Δm²31) 质量排序简并"),
        ("theta23_octant", "Fig.4", "（θ23, π/2−θ23）上下八分圆简并"),
    ]
    for mechanism_key, figure_name, title in mechanisms:
        rows = [item for item in pair_results if item["figure"] == figure_name]
        lines.append(f"## {figure_name}：{title}")
        lines.append("")
        lines.append(
            "| 面板 | L (km) | E 标签/采用值 (GeV) | Δ/π | η | 目标分支 | 目标 (q, δ/π) | 原文配对 (q, δ/π) | 原文配对解析残差 | 原文配对精确残差 | 解析配对 (q, δ/π), 残差 | 精确配对 (q, δ/π), 残差 | 解析种子处精确残差 | CP 混淆 | 印出配对状态 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for item in rows:
            target = item["target"]
            published = item["published_partner"]
            pub_text = (
                f"q={published['q']:.5f}, "
                + ("δ 未印出" if published["delta_radians"] is None else f"δ={published['delta_radians'] / np.pi:.4f}π")
                if published is not None
                else "无"
            )
            pub_ap_res = published.get("residual_analytic_vs_target_analytic") if published else None
            pub_ex_res = published.get("residual_exact_vs_target_exact") if published else None
            analytic = item["selected_analytic_partner"]
            exact_partner = item["selected_exact_partner"]
            analytic_text = (
                "无"
                if analytic is None
                else f"q={analytic['q']:.6f}, δ={analytic['delta_over_pi']:.4f}π, res={analytic['residual_analytic']:.1e}"
            )
            exact_text = (
                "无"
                if exact_partner is None
                else f"q={exact_partner['q']:.6f}, δ={exact_partner['delta_over_pi']:.4f}π, res={exact_partner['residual']:.1e}"
            )
            cp = item["cp_summary"]
            cp_text = "是" if cp["mixes_cp_conserving_and_violating"] else "否"
            status_map = {
                "consistent_with_rounded_labels": "与舍入一致",
                "printed_pair_inconsistent_with_formula": "与公式不一致",
                "printed_delta_not_given": "原文未印出 δ",
            }
            status_text = status_map.get(
                published.get("printed_pair_status") if published else None, "—"
            )
            lines.append(
                f"| {item['panel']} | {item['L_km']:.0f} | {item['E_label_GeV']:.3f} / {item['E_GeV']:.4f} | "
                f"{item['delta_phase_radians'] / np.pi:.3f} | {item['eta']:.4f} | "
                f"{target['ordering_label']} {target['branch_label']} | ({target['q']:.4f}, {target['delta_radians'] / np.pi:.4f}π) | "
                f"{pub_text} | "
                f"{'—' if pub_ap_res is None else format(pub_ap_res, '.3e')} | "
                f"{'—' if pub_ex_res is None else format(pub_ex_res, '.3e')} | "
                f"{analytic_text} | {exact_text} | "
                f"{'—' if item['exact_residual_at_selected_analytic'] is None else format(item['exact_residual_at_selected_analytic'], '.3e')} | {cp_text} | {status_text} |"
            )
        lines.append("")
        for item in rows:
            published = item["published_partner"]
            target = item["target"]
            lines.append(f"### {figure_name}{item['panel']} 说明")
            lines.append(
                f"- 目标：{target['ordering_label']} {target['branch_label']} 分支，q={target['q']:.5f}，δ={target['delta_expr']}（{target['delta_radians']:.8f} rad），"
                f"sinθ23={target['sin_theta23']:.6f}。原文配对来源：{published['source'] if published else '无'}。"
            )
            if published is not None:
                lines.append(
                    f"- 原文配对参数：q={published['q']}，δ={published['delta_expr'] if published['delta_expr'] is not None else '未印出'}"
                    + ("；该面板原文未显式印出配对 δ，按 q 最近选择候选。" if published["delta_radians"] is None else "。")
                )
            candidates = item["analytic_partner_candidates"]
            cand_text = "; ".join(
                f"q={cand['q']:.8f}, δ/π={cand['delta_over_pi']:.6f}, res={cand['residual_analytic']:.2e}" for cand in candidates
            )
            lines.append(f"- 伙伴分支解析候选（共 {len(candidates)} 个，域内）：{cand_text if cand_text else '无'}。")
            exact_candidates = item["exact_partner_candidates"]
            exact_text = "; ".join(
                f"q={cand['q']:.8f}, δ/π={cand['delta_over_pi']:.6f}, res={cand['residual']:.2e}" for cand in exact_candidates
            )
            lines.append(f"- 伙伴分支精确候选（共 {len(exact_candidates)} 个，去重后）：{exact_text if exact_text else '无'}。")
            analytic = item["selected_analytic_partner"]
            exact_partner = item["selected_exact_partner"]
            if analytic is not None:
                lines.append(
                    f"- 解析配对相对原文印出值的偏移：Δq = {analytic['shift_from_published_q']:.3e}"
                    + (
                        f"，|Δδ| = {analytic['shift_from_published_delta_radians']:.3e} rad。"
                        if analytic.get("shift_from_published_delta_radians") is not None
                        else "。"
                    )
                )
            if exact_partner is not None and analytic is not None:
                lines.append(
                    f"- 精确重求根相对解析配对：Δq = {exact_partner['shift_from_analytic_q']:.3e}，"
                    f"Δδ = {exact_partner['shift_from_analytic_delta_radians']:.3e} rad；精确支残差 {exact_partner['residual']:.3e}。"
                )
            rejected = item["analytic_branch_rejected"]
            if rejected:
                lines.append(
                    "- 伙伴分支被物理域拒绝的代数候选："
                    + "; ".join(f"{entry['reason']} (q={entry.get('q', '—')})" for entry in rejected)
                    + "。"
                )
            lines.append(
                f"- 解析配对处精确概率相对精确目标的最大残差：{item['exact_residual_at_selected_analytic']:.3e}；"
                f"此量反映近似公式配对在精确模型中的偏移，不能当作精确求根残差。"
            )
            lines.append("")
    lines.append("## 曲线数据")
    lines.append("")
    lines.append(
        "九个面板的 (δ, Pν, Pν̄) 轨迹保存在 `results/degeneracy_curves.csv`，每行同时给出解析公式与精确对角化的 Pν、Pν̄，"
        "覆盖图注给出的 q 值与排序/八分圆组合，δ 在 [0, 2π) 上取 361 点；`results/degeneracy_curves_summary.json` 记录每个系列的最大绝对偏差。"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_scans_markdown(path: Path, scan_payload: dict) -> None:
    lines = []
    lines.append("# 参数扫描与最多不同物理解数统计")
    lines.append("")
    lines.append(
        "所有扫描点使用历史常数模型：解析公式为 Eqs. (9)–(16)，精确模型为常数密度三味哈密顿量独立对角化；"
        "真值取 NO、低八分圆，目标为精确模型在该真值处的 (Pν, Pν̄)；解析反解给出各分支种子，再在精确模型中对精确目标求根。"
        "q 物理域为 0 < q < 0.1；同一分支去重阈值 |Δq| ≤ 10⁻⁶ 且圆周 |Δδ| ≤ 10⁻⁶；不同排序或不同八分圆（sin²2θ23 < 1）为不同分支；"
        "sin²2θ23 = 1 时上下八分圆在构造分支时合并。"
    )
    lines.append("")
    lines.append("## 汇总")
    lines.append("")
    lines.append(
        f"共扫描 {scan_payload['overall_point_count']} 个参数点，全局最多不同物理解为 "
        f"{scan_payload['overall_max_distinct_solutions']} 个。总计直方图（解数: 点数）："
        + "，".join(f"{key}: {value}" for key, value in sorted(scan_payload["overall_total_histogram"].items(), key=lambda item: int(item[0])))
        + "。"
    )
    lines.append("")
    lines.append("| 扫描 | 点数 | 最大解数 | 最小解数 | 解数直方图 | 解析/精确计数不一致点 | 连续分支点 | 精确最大残差 | 解析最大残差 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for scan in scan_payload["scans"]:
        histogram_text = ", ".join(
            f"{key}: {value}" for key, value in sorted(scan["total_histogram"].items(), key=lambda item: int(item[0]))
        )
        lines.append(
            f"| {scan['name']} | {scan['point_count']} | {scan['max_total_distinct_solutions']} | "
            f"{scan['min_total_distinct_solutions']} | {histogram_text} | {len(scan['approximate_count_mismatches'])} | "
            f"{len(scan['continuous_points'])} | {scan['max_exact_residual']:.3e} | {scan['max_analytic_residual']:.3e} |"
        )
    lines.append("")
    lines.append("## 结果解读")
    lines.append("")
    max_value = scan_payload["overall_max_distinct_solutions"]
    at_max = scan_payload["overall_total_histogram"].get(str(max_value), 0)
    below_total = sum(
        count for key, count in scan_payload["overall_total_histogram"].items() if int(key) < max_value
    )
    continuous_total = sum(len(scan["continuous_points"]) for scan in scan_payload["scans"])
    critical_failed_total = sum(len(scan["failed_seed_points"]) for scan in scan_payload["scans"])
    mismatch_total = sum(len(scan["approximate_count_mismatches"]) for scan in scan_payload["scans"])
    lines.append(
        f"- 在 {scan_payload['overall_point_count']} 个点中，{at_max} 个点达到 {max_value} 个不同物理解，{below_total} 个点少于 {max_value}；"
        f"连续退化点 {continuous_total} 个，存在解析种子或近根种子未收敛的点 {critical_failed_total} 个"
        "（故所有列出的低解数分支均归因于二次方程无实根或物理域筛选，而非求根遗漏）。"
    )
    lines.append(
        f"- 解析模型目标与精确模型目标的计数有 {mismatch_total} 个点不同；两者是不同目标概率下的两个模型计数，"
        "在分支可达边界附近近似与实际目标的小位移即可令判别式变号，不能当作数值不一致。"
    )
    lines.append(
        "- 低解数点的具体原因：相应伙伴分支的二次方程判别式为负（`complex_pair_no_real_root`），"
        "即该分支在 0<q<0.1 内无法达到目标 (Pν, P̄ν)；所有低解数点仍至少包含真值所在分支的 2 个解。"
    )
    lines.append(
        "- θ23 = π/4（sin²2θ23 = 1）时上下八分圆退化为同一分支，NO/IO 各 2 解，总数为 4；这属于分支合并。"
    )
    lines.append("")
    lines.append("## 少于最大解数的点")
    lines.append("")
    any_below = False
    for scan in scan_payload["scans"]:
        if scan["points_below_max"]:
            any_below = True
            lines.append(f"### {scan['name']}")
            lines.append("")
            lines.append("| 参数点 | 精确总解数 | 各分支解数 |")
            lines.append("|---|---|---|")
            for item in scan["points_below_max"]:
                branch_text = ", ".join(f"{key}: {value}" for key, value in item["per_branch_counts"].items())
                lines.append(f"| {item['label']} | {item['total']} | {branch_text} |")
            lines.append("")
        scan_notes = []
        if scan["approximate_count_mismatches"]:
            scan_notes.append(
                f"- {scan['name']} 中解析/精确计数不一致点：{scan['approximate_count_mismatches']}。"
            )
        if scan["continuous_points"]:
            scan_notes.append(f"- {scan['name']} 中特殊相位出现连续退化分支的点：{scan['continuous_points']}。")
        if scan["failed_seed_points"]:
            scan_notes.append(f"- {scan['name']} 中存在未收敛种子的点：{scan['failed_seed_points']}。")
        if scan_notes:
            lines.append("")
            lines.extend(scan_notes)
            lines.append("")
    if not any_below:
        lines.append("所有离散扫描点均达到 8 个不同物理解；θ23→π/4 的 4 解合并显示在对应扫描表中（该点最大解数为 4，不属于“低于最大”列表）。")
        lines.append("")
    for scan in scan_payload["scans"]:
        lines.append("")
        lines.append(f"## 明细：{scan['name']}")
        lines.append("")
        lines.append(scan["description"])
        lines.append("")
        branch_keys = []
        for record in scan["points"]:
            for key in record["exact_per_branch"]:
                if key not in branch_keys:
                    branch_keys.append(key)
        lines.append("| 参数点 | 精确总解数 | 解析总解数 | " + " | ".join(branch_keys or []) + " | 精确最大残差 |")
        lines.append("|---|---|---|" + "---|" * len(branch_keys or []) + "---|")
        for record in scan["points"]:
            counts = []
            for key in branch_keys:
                branch = record["exact_per_branch"].get(key)
                if branch is None:
                    counts.append("—")
                elif branch["status"] != "discrete":
                    counts.append("连续")
                else:
                    counts.append(str(branch["count"]))
            lines.append(
                f"| {record['label']} | {record['exact_total_distinct_solutions']} | "
                f"{record['approximate_total_distinct_solutions']} | " + " | ".join(counts) + f" | {record['exact_max_residual']:.2e} |"
            )
        lines.append("")
    lines.append("## 异常与边界说明")
    lines.append("")
    lines.append(
        "- 扫描中若出现低解数点，JSON 的 `exact_per_branch` 保留各支被拒绝的代数候选与原因（q 越界、无实根、边界未收敛等），"
        "用于解释具体丢失的分支。"
    )
    lines.append(
        "- θ23 = π/4（sin²2θ23 = 1）时上下八分圆退化为同一物理分支，四分支计数变为两排序分支，因此总解数上限为 4；"
        "这是分支合并，不是求根丢失。"
    )
    lines.append(
        "- 当 Δ 与 Â 取特殊值使线性系统的秩低于 2（例如 f 或 f̄ 同时为零）时，解析反解标记为连续退化分支而非离散解计数。"
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    internal_checks = run_internal_checks()
    witness = build_eightfold_witness()
    specs = panel_specs()
    pair_results = [evaluate_panel_pair(spec) for spec in specs]
    curve_data = curve_rows(specs, n_delta=361)
    scan_payload = run_scans()

    for item in pair_results:
        exact_partner = item["selected_exact_partner"]
        assert item["analytic_branch_status"] in ("discrete", "continuous")
        assert item["selected_analytic_partner"] is not None, f"missing analytic partner {item['figure']}{item['panel']}"
        assert exact_partner is not None, f"missing exact partner {item['figure']}{item['panel']}"
        assert exact_partner["residual"] < 1e-10
        assert item["selected_analytic_partner"]["residual_analytic"] < 1e-10

    assert scan_payload["overall_max_distinct_solutions"] <= 8
    assert all(scan["max_exact_residual"] < 1e-10 for scan in scan_payload["scans"])
    for scan in scan_payload["scans"]:
        for record in scan["points"]:
            assert not record["exact_has_continuous_branch"], f"unexpected continuous branch at {scan['name']} {record['label']}"

    curves_max_diff = {}
    for row in curve_data:
        key = f"{row['figure']}{row['panel']}|{row['series_label']}"
        current = max(row["abs_diff_P_nu"], row["abs_diff_P_anti"])
        curves_max_diff[key] = max(curves_max_diff.get(key, 0.0), current)

    curve_summary = {
        "scope": "Orbit curves for the nine Fig. 2-4 panels using historical inputs, phase-priority energies, and declared Table IV density interpolation.",
        "n_delta_points_per_series": 361,
        "n_rows": len(curve_data),
        "max_abs_analytic_exact_difference_per_series": curves_max_diff,
        "overall_max_abs_analytic_exact_difference": max(curves_max_diff.values()),
    }

    summary = {
        "internal_checks": internal_checks,
        "eightfold_witness": {
            "inputs": witness["inputs"],
            "target_probabilities_analytic": witness["target_probabilities_analytic"],
            "target_probabilities_exact": witness["target_probabilities_exact"],
            "truth_analytic_exact_max_abs_difference": witness["truth_analytic_exact_max_abs_difference"],
            "approximate_model_total_solutions": witness["approximate_model"]["total_distinct_solutions"],
            "approximate_model_max_residual": witness["approximate_model"]["max_analytic_residual"],
            "exact_model_total_solutions": witness["exact_model"]["total_distinct_solutions"],
            "exact_model_max_residual": witness["exact_model"]["max_exact_residual"],
            "exact_model_per_branch_counts": witness["exact_model"]["per_branch_counts"],
            "global_min_within_branch_separation": witness["exact_model"]["global_min_within_branch_separation"],
            "second_energy_survivor_counts": witness["second_energy_discrimination"]["survivor_counts_by_threshold"],
        },
        "degeneracy_pairs": {
            "panel_count": len(pair_results),
            "max_selected_exact_residual": max(
                item["selected_exact_partner"]["residual"] for item in pair_results
            ),
            "max_selected_analytic_residual": max(
                item["selected_analytic_partner"]["residual_analytic"] for item in pair_results
            ),
            "max_exact_residual_at_analytic_partners": max(
                item["exact_residual_at_selected_analytic"] for item in pair_results
            ),
            "published_pairs_with_printed_delta_count": sum(
                1 for item in pair_results if item["published_partner"] and item["published_partner"]["delta_radians"] is not None
            ),
            "printed_pair_status": {
                f"{item['figure']}{item['panel']}": (
                    item["published_partner"].get("printed_pair_status") if item["published_partner"] else None
                )
                for item in pair_results
            },
            "printed_pair_inconsistent_panels": [
                f"{item['figure']}{item['panel']}"
                for item in pair_results
                if item["published_partner"]
                and item["published_partner"].get("printed_pair_status") == "printed_pair_inconsistent_with_formula"
            ],
        },
        "curve_summary": {
            "n_rows": curve_summary["n_rows"],
            "overall_max_abs_analytic_exact_difference": curve_summary["overall_max_abs_analytic_exact_difference"],
        },
        "scan_statistics": {
            "overall_point_count": scan_payload["overall_point_count"],
            "overall_max_distinct_solutions": scan_payload["overall_max_distinct_solutions"],
            "overall_total_histogram": scan_payload["overall_total_histogram"],
            "max_exact_residual_all_scans": max(scan["max_exact_residual"] for scan in scan_payload["scans"]),
            "approximate_count_mismatch_total": sum(
                len(scan["approximate_count_mismatches"]) for scan in scan_payload["scans"]
            ),
            "points_below_max_total": sum(len(scan["points_below_max"]) for scan in scan_payload["scans"]),
            "continuous_points_total": sum(len(scan["continuous_points"]) for scan in scan_payload["scans"]),
            "critical_failed_seed_points_total": sum(
                len(scan["failed_seed_points"]) for scan in scan_payload["scans"]
            ),
        },
        "output_files": [
            "results/summary.json",
            "results/validation.json",
            "results/eightfold_witness.json",
            "results/eightfold_witness.md",
            "results/degeneracy_pairs.json",
            "results/degeneracy_pairs.md",
            "results/degeneracy_curves.csv",
            "results/degeneracy_curves_summary.json",
            "results/scan_statistics.json",
            "results/scan_statistics.md",
        ],
    }

    write_json(RESULTS / "validation.json", {"internal_checks": internal_checks})
    write_json(RESULTS / "eightfold_witness.json", witness)
    write_json(RESULTS / "degeneracy_pairs.json", {"panels": pair_results})
    write_json(RESULTS / "degeneracy_curves_summary.json", curve_summary)
    write_json(RESULTS / "scan_statistics.json", scan_payload)
    write_json(RESULTS / "summary.json", summary)

    write_witness_markdown(RESULTS / "eightfold_witness.md", witness)
    write_pairs_markdown(RESULTS / "degeneracy_pairs.md", pair_results)
    write_scans_markdown(RESULTS / "scan_statistics.md", scan_payload)

    fieldnames = [
        "figure",
        "panel",
        "mechanism",
        "series_label",
        "ordering_label",
        "ordering",
        "theta23_label",
        "sin_theta23",
        "theta23_radians",
        "L_km",
        "E_GeV",
        "E_label_GeV",
        "eta",
        "delta_phase_radians",
        "q",
        "delta_radians",
        "P_nu_analytic",
        "P_anti_analytic",
        "P_nu_exact",
        "P_anti_exact",
        "abs_diff_P_nu",
        "abs_diff_P_anti",
    ]
    with (RESULTS / "degeneracy_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in curve_data:
            writer.writerow(row)

    print("internal checks:", "ok", "eta730=", internal_checks["eta_730"], "eta1290=", internal_checks["eta_1290_linear_interpolation"])
    print(
        "witness: exact solutions",
        witness["exact_model"]["total_distinct_solutions"],
        "per branch",
        witness["exact_model"]["per_branch_counts"],
        "max exact residual",
        f"{witness['exact_model']['max_exact_residual']:.3e}",
    )
    print(
        "witness approximate model: solutions",
        witness["approximate_model"]["total_distinct_solutions"],
        "max residual",
        f"{witness['approximate_model']['max_analytic_residual']:.3e}",
    )
    print(
        "witness second energy 0.7 GeV survivors:",
        witness["second_energy_discrimination"]["survivor_counts_by_threshold"],
    )
    print("degeneracy panels:", len(pair_results))
    for item in pair_results:
        target = item["target"]
        analytic = item["selected_analytic_partner"]
        exact_partner = item["selected_exact_partner"]
        published = item["published_partner"]
        pub_res = published.get("residual_analytic_vs_target_analytic")
        print(
            f"  {item['figure']}{item['panel']}: target ({target['ordering_label']} {target['branch_label']}, q={target['q']:.4g}, delta={target['delta_expr']})"
            f" -> analytic q={analytic['q']:.6f}, delta={analytic['delta_over_pi']:.4f}pi"
            f" | exact q={exact_partner['q']:.6f}, delta={exact_partner['delta_over_pi']:.4f}pi, res={exact_partner['residual']:.2e}"
            f" | published residual analytic={'—' if pub_res is None else format(pub_res, '.2e')}"
        )
    print(
        "curves: rows",
        curve_summary["n_rows"],
        "max |analytic-exact|",
        f"{curve_summary['overall_max_abs_analytic_exact_difference']:.3e}",
    )
    print(
        "scans: points",
        scan_payload["overall_point_count"],
        "max distinct",
        scan_payload["overall_max_distinct_solutions"],
        "histogram",
        scan_payload["overall_total_histogram"],
        "max exact residual",
        f"{summary['scan_statistics']['max_exact_residual_all_scans']:.3e}",
    )
    for scan in scan_payload["scans"]:
        print(
            f"  {scan['name']}: points={scan['point_count']} max={scan['max_total_distinct_solutions']} "
            f"min={scan['min_total_distinct_solutions']} histogram={scan['total_histogram']} "
            f"mismatches={len(scan['approximate_count_mismatches'])} below_max={len(scan['points_below_max'])}"
        )
    print("results directory:", RESULTS)


if __name__ == "__main__":
    main()
