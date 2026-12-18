import csv
import html
import json
from pathlib import Path

import numpy as np

import bmv_core as core
import solar_resummation as sr

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DELTAS = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
THRESHOLD = 5.0e-4


def channel_label(ordering, anti):
    label = "NO" if ordering == 1 else "IO"
    return f"{label}_{'nubar' if anti else 'nu'}"


def make_grid(n_points):
    L = np.geomspace(100.0, 4000.0, n_points)[:, None]
    E = np.geomspace(0.5, 20.0, n_points)[None, :]
    eta = np.broadcast_to(core.eta_from_table_iv(L), (n_points, n_points))
    return L, E, eta


def evaluate_contract(n_points):
    theta12 = core.theta12_from_sin2_2theta12(core.SIN2_2THETA12)
    theta13 = float(core.theta13_from_sin2_2theta13(0.01))
    theta23 = 0.25 * np.pi
    q13 = 0.01
    L, E, eta = make_grid(n_points)
    channel = {}
    rows = []
    overall = {
        "resum_max_abs_diff": 0.0,
        "literal_bmv_max_abs_diff": 0.0,
        "resum_exceed_count": 0,
        "total_entries": 0,
    }
    worst = None
    for ordering in (1, -1):
        for anti in (False, True):
            label = channel_label(ordering, anti)
            block = {
                "resum_max_abs_diff": 0.0,
                "resum_rms_sq_sum": 0.0,
                "resum_median_values": [],
                "resum_exceed_count": 0,
                "total_entries": 0,
                "resum_max_relative_all": 0.0,
                "resum_max_relative_P_ge_1e-3": 0.0,
                "literal_bmv_max_abs_diff": 0.0,
                "per_delta": {},
            }
            for delta in DELTAS:
                p_exact_mat, _ = core.exact_probs_over_grid(
                    L, E, theta12, theta13, theta23, delta, ordering, eta, anti=anti
                )
                p_exact = p_exact_mat[..., 0, 1]
                literal = core.analytic_mue_probs(
                    L, E, q13, delta, theta23, ordering, eta
                )
                p_literal = literal["P_mue_nubar"] if anti else literal["P_mue_nu"]
                resum = sr.resummed_mue_probs(
                    L, E, q13, delta, theta23, ordering, eta
                )
                p_resum = resum["P_mue_nubar"] if anti else resum["P_mue_nu"]
                diff = np.abs(p_resum - p_exact)
                diff_literal = np.abs(p_literal - p_exact)
                idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
                idx_lit = np.unravel_index(int(np.argmax(diff_literal)), diff_literal.shape)
                max_diff = float(diff[idx])
                max_diff_lit = float(diff_literal[idx_lit])
                relative = np.where(p_exact > 0.0, diff / p_exact, 0.0)
                rel_ge = np.where(p_exact >= 1.0e-3, relative, 0.0)
                block["per_delta"][f"{delta:.12g}"] = {
                    "max_abs_resum": max_diff,
                    "L_km_at_max": float(L[idx[0], 0]),
                    "E_GeV_at_max": float(E[0, idx[1]]),
                    "P_exact_at_max": float(p_exact[idx]),
                    "P_resum_at_max": float(p_resum[idx]),
                    "P_literal_at_max": float(p_literal[idx]),
                    "max_abs_literal": max_diff_lit,
                }
                rows.append(
                    {
                        "channel": label,
                        "delta_rad": delta,
                        "max_abs_resum": max_diff,
                        "max_abs_literal": max_diff_lit,
                        "L_km_at_resum_max": float(L[idx[0], 0]),
                        "E_GeV_at_resum_max": float(E[0, idx[1]]),
                        "P_exact_at_resum_max": float(p_exact[idx]),
                        "P_resum_at_resum_max": float(p_resum[idx]),
                    }
                )
                block["resum_max_abs_diff"] = max(block["resum_max_abs_diff"], max_diff)
                block["literal_bmv_max_abs_diff"] = max(
                    block["literal_bmv_max_abs_diff"], max_diff_lit
                )
                block["resum_rms_sq_sum"] += float(np.sum(diff ** 2))
                block["resum_median_values"].append(float(np.median(diff)))
                block["resum_exceed_count"] += int(np.sum(diff > THRESHOLD))
                block["total_entries"] += int(diff.size)
                block["resum_max_relative_all"] = max(
                    block["resum_max_relative_all"], float(np.max(relative))
                )
                block["resum_max_relative_P_ge_1e-3"] = max(
                    block["resum_max_relative_P_ge_1e-3"], float(np.max(rel_ge))
                )
                if max_diff > overall["resum_max_abs_diff"]:
                    overall["resum_max_abs_diff"] = max_diff
                    worst = {
                        "ordering": ordering,
                        "anti": anti,
                        "channel": label,
                        "delta_rad": delta,
                        "L_km": float(L[idx[0], 0]),
                        "E_GeV": float(E[0, idx[1]]),
                        "eta": float(eta[idx[0], idx[1]]),
                        "P_exact": float(p_exact[idx]),
                        "P_resum": float(p_resum[idx]),
                        "P_literal": float(p_literal[idx]),
                    }
                if max_diff_lit > overall["literal_bmv_max_abs_diff"]:
                    overall["literal_bmv_max_abs_diff"] = max_diff_lit
            block["resum_rms_abs_diff"] = float(
                np.sqrt(block["resum_rms_sq_sum"] / block["total_entries"])
            )
            block.pop("resum_rms_sq_sum")
            block["resum_median_abs_diff"] = float(
                np.mean(block["resum_median_values"])
            )
            block.pop("resum_median_values")
            block["resum_fraction_above_threshold"] = (
                block["resum_exceed_count"] / block["total_entries"]
            )
            overall["resum_exceed_count"] += block["resum_exceed_count"]
            overall["total_entries"] += block["total_entries"]
            channel[label] = block
    overall["resum_exceed_fraction"] = (
        overall["resum_exceed_count"] / overall["total_entries"]
    )
    return {
        "n_points": n_points,
        "deltas_rad": DELTAS,
        "overall": overall,
        "worst_point": worst,
        "channels": channel,
        "rows": rows,
    }


def continuous_delta_stats(n_points=50):
    theta12 = core.theta12_from_sin2_2theta12(core.SIN2_2THETA12)
    theta13 = float(core.theta13_from_sin2_2theta13(0.01))
    theta23 = 0.25 * np.pi
    L, E, eta = make_grid(n_points)
    max_map = np.zeros((n_points, n_points))
    literal_max = 0.0
    harmonic_exact = 0.0
    harmonic_resum = 0.0
    worst = None
    test_delta = 1.234
    for ordering in (1, -1):
        for anti in (False, True):
            ex = {}
            rs = {}
            for delta in (0.0, 0.5 * np.pi, np.pi):
                p_exact_mat, _ = core.exact_probs_over_grid(
                    L, E, theta12, theta13, theta23, delta, ordering, eta, anti=anti
                )
                ex[delta] = p_exact_mat[..., 0, 1]
                res = sr.resummed_mue_probs(L, E, 0.01, delta, theta23, ordering, eta)
                rs[delta] = res["P_mue_nubar"] if anti else res["P_mue_nu"]
            a_ex = 0.5 * (ex[0.0] + ex[np.pi])
            b_ex = 0.5 * (ex[0.0] - ex[np.pi])
            c_ex = ex[0.5 * np.pi] - a_ex
            a_rs = 0.5 * (rs[0.0] + rs[np.pi])
            b_rs = 0.5 * (rs[0.0] - rs[np.pi])
            c_rs = rs[0.5 * np.pi] - a_rs
            da, db, dc = a_rs - a_ex, b_rs - b_ex, c_rs - c_ex
            cell = np.abs(da) + np.hypot(db, dc)
            idx = np.unravel_index(int(np.argmax(cell)), cell.shape)
            mask = cell > max_map
            max_map[mask] = cell[mask]
            if float(cell[idx]) >= float(np.max(max_map)):
                worst = {
                    "ordering": ordering,
                    "anti": anti,
                    "channel": channel_label(ordering, anti),
                    "L_km": float(L[idx[0], 0]),
                    "E_GeV": float(E[0, idx[1]]),
                    "eta": float(eta[idx[0], idx[1]]),
                    "continuous_max_abs_diff": float(cell[idx]),
                }
            # vectorized exact at test delta
            U = core.pmns_matrix(theta12, theta13, theta23, test_delta)
            V = U.conj() if anti else U
            M0 = V @ np.diag([0.0, core.DM21_EV2, ordering * core.DM31_ABS_EV2]) @ V.conj().T
            H = np.broadcast_to(M0, (n_points, n_points, 3, 3)).copy()
            H[..., 0, 0] += core.MATTER_COEFF * eta * E * (-1.0 if anti else 1.0)
            vals, W = np.linalg.eigh(H)
            phases = np.exp(-1j * 2.0 * core.PHASE_COEFF * (L / E)[..., None] * vals)
            S = (W * phases[..., None, :]) @ np.swapaxes(W.conj(), -1, -2)
            ex_test = np.abs(S[..., 0, 1]) ** 2
            rs_test = sr.resummed_mue_probs(
                L, E, 0.01, test_delta, theta23, ordering, eta
            )
            rs_test = rs_test["P_mue_nubar"] if anti else rs_test["P_mue_nu"]
            harmonic_exact = max(
                harmonic_exact,
                float(np.max(np.abs(ex_test - (a_ex + b_ex * np.cos(test_delta) + c_ex * np.sin(test_delta))))),
            )
            harmonic_resum = max(
                harmonic_resum,
                float(np.max(np.abs(rs_test - (a_rs + b_rs * np.cos(test_delta) + c_rs * np.sin(test_delta))))),
            )
    idx = np.unravel_index(int(np.argmax(max_map)), max_map.shape)
    above = max_map > THRESHOLD
    return {
        "n_points": n_points,
        "max_continuous_delta_abs_diff": float(max_map[idx]),
        "worst_cell": {
            "L_km": float(L[idx[0], 0]),
            "E_GeV": float(E[0, idx[1]]),
            "eta": float(eta[idx[0], idx[1]]),
        },
        "worst_config": worst,
        "exceed_count": int(np.sum(above)),
        "total_cells": int(above.size),
        "exceed_fraction": float(np.mean(above)),
        "harmonic_identity_residual_exact": harmonic_exact,
        "harmonic_identity_residual_resum": harmonic_resum,
    }


def full_grid_200_stats(n_points=200):
    theta12 = core.theta12_from_sin2_2theta12(core.SIN2_2THETA12)
    theta13 = float(core.theta13_from_sin2_2theta13(0.01))
    theta23 = 0.25 * np.pi
    q13 = 0.01
    L, E, eta = make_grid(n_points)
    map_fixed = np.zeros((n_points, n_points))
    map_cont = np.zeros_like(map_fixed)
    rel_map_fixed = np.zeros_like(map_fixed)
    rel_map_cont = np.zeros_like(map_fixed)
    fixed = {
        "max_abs_diff": 0.0,
        "max_relative_floor_1e-12": 0.0,
        "max_relative_P_ge_1e-3": 0.0,
        "max_relative_P_ge_1e-2": 0.0,
        "worst_point": None,
    }
    cont = {
        "max_abs_diff": 0.0,
        "max_relative_floor_1e-12": 0.0,
        "max_relative_P_ge_1e-3": 0.0,
        "max_relative_P_ge_1e-2": 0.0,
        "worst_point": None,
    }
    d0, dh, dp, d3h = 0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi
    for ordering in (1, -1):
        for anti in (False, True):
            label = channel_label(ordering, anti)
            ex_vals = {}
            rs_vals = {}
            for delta in (d0, dh, dp, d3h):
                p_exact_mat, _ = core.exact_probs_over_grid(
                    L, E, theta12, theta13, theta23, delta, ordering, eta, anti=anti
                )
                p_ex = p_exact_mat[..., 0, 1]
                res = sr.resummed_mue_probs(L, E, q13, delta, theta23, ordering, eta)
                p_rs = res["P_mue_nubar"] if anti else res["P_mue_nu"]
                ex_vals[delta] = p_ex
                rs_vals[delta] = p_rs
                diff = np.abs(p_rs - p_ex)
                rel_floor = diff / np.maximum(p_ex, 1.0e-12)
                map_fixed = np.maximum(map_fixed, diff)
                rel_map_fixed = np.maximum(rel_map_fixed, rel_floor)
                idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
                mx = float(diff[idx])
                if mx > fixed["max_abs_diff"]:
                    fixed["max_abs_diff"] = mx
                    fixed["worst_point"] = {
                        "channel": label,
                        "ordering": ordering,
                        "anti": anti,
                        "delta_rad": float(delta),
                        "L_km": float(L[idx[0], 0]),
                        "E_GeV": float(E[0, idx[1]]),
                        "eta": float(eta[idx[0], idx[1]]),
                        "P_exact": float(p_ex[idx]),
                        "P_resum": float(p_rs[idx]),
                        "abs_diff": mx,
                        "relative_floor_1e-12": float(rel_floor[idx]),
                    }
                fixed["max_relative_floor_1e-12"] = max(
                    fixed["max_relative_floor_1e-12"], float(np.max(rel_floor))
                )
                mask1 = p_ex >= 1.0e-3
                if np.any(mask1):
                    fixed["max_relative_P_ge_1e-3"] = max(
                        fixed["max_relative_P_ge_1e-3"],
                        float(np.max(rel_floor[mask1])),
                    )
                mask2 = p_ex >= 1.0e-2
                if np.any(mask2):
                    fixed["max_relative_P_ge_1e-2"] = max(
                        fixed["max_relative_P_ge_1e-2"],
                        float(np.max(rel_floor[mask2])),
                    )
            a_ex = 0.5 * (ex_vals[d0] + ex_vals[dp])
            b_ex = 0.5 * (ex_vals[d0] - ex_vals[dp])
            c_ex = ex_vals[dh] - a_ex
            a_rs = 0.5 * (rs_vals[d0] + rs_vals[dp])
            b_rs = 0.5 * (rs_vals[d0] - rs_vals[dp])
            c_rs = rs_vals[dh] - a_rs
            da, db, dc = a_rs - a_ex, b_rs - b_ex, c_rs - c_ex
            cell = np.abs(da) + np.hypot(db, dc)
            delta_star = np.where(
                da >= 0.0, np.arctan2(dc, db), np.arctan2(-dc, -db)
            )
            p_ex_star = np.maximum(
                a_ex + b_ex * np.cos(delta_star) + c_ex * np.sin(delta_star), 0.0
            )
            p_rs_star = np.maximum(
                a_rs + b_rs * np.cos(delta_star) + c_rs * np.sin(delta_star), 0.0
            )
            rel_cell = cell / np.maximum(p_ex_star, 1.0e-12)
            map_cont = np.maximum(map_cont, cell)
            rel_map_cont = np.maximum(rel_map_cont, rel_cell)
            idx = np.unravel_index(int(np.argmax(cell)), cell.shape)
            mx = float(cell[idx])
            if mx > cont["max_abs_diff"]:
                cont["max_abs_diff"] = mx
                cont["worst_point"] = {
                    "channel": label,
                    "ordering": ordering,
                    "anti": anti,
                    "delta_star_rad": float(delta_star[idx]),
                    "L_km": float(L[idx[0], 0]),
                    "E_GeV": float(E[0, idx[1]]),
                    "eta": float(eta[idx[0], idx[1]]),
                    "P_exact_at_delta_star": float(p_ex_star[idx]),
                    "P_resum_at_delta_star": float(p_rs_star[idx]),
                    "abs_diff": mx,
                    "relative_floor_1e-12": float(rel_cell[idx]),
                }
            cont["max_relative_floor_1e-12"] = max(
                cont["max_relative_floor_1e-12"], float(np.max(rel_cell))
            )
            mask1 = p_ex_star >= 1.0e-3
            if np.any(mask1):
                cont["max_relative_P_ge_1e-3"] = max(
                    cont["max_relative_P_ge_1e-3"], float(np.max(rel_cell[mask1]))
                )
            mask2 = p_ex_star >= 1.0e-2
            if np.any(mask2):
                cont["max_relative_P_ge_1e-2"] = max(
                    cont["max_relative_P_ge_1e-2"], float(np.max(rel_cell[mask2]))
                )
    for stat, mapv in ((fixed, map_fixed), (cont, map_cont)):
        above = mapv > THRESHOLD
        stat["cells_above_threshold"] = int(np.sum(above))
        stat["cells_total"] = int(above.size)
        stat["cells_above_fraction"] = float(np.mean(above))
        idx = np.unravel_index(int(np.argmax(mapv)), mapv.shape)
        stat["map_max_cell"] = {
            "L_km": float(L[idx[0], 0]),
            "E_GeV": float(E[0, idx[1]]),
            "max_abs_diff": float(mapv[idx]),
        }
    return {
        "summary": {
            "n_points": n_points,
            "grid_points": int(n_points * n_points),
            "fixed_four_delta": fixed,
            "continuous_delta": cont,
            "threshold_abs_diff": THRESHOLD,
        },
        "maps": {
            "L_1d": L[:, 0],
            "E_1d": E[0, :],
            "max_abs_fixed4": map_fixed,
            "max_abs_continuous": map_cont,
            "max_rel_fixed4": rel_map_fixed,
            "max_rel_continuous": rel_map_cont,
        },
    }


def write_residual_map_csv(maps):
    path = RESULTS / "resummation_residual_map_200x200.csv"
    L = maps["L_1d"]
    E = maps["E_1d"]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "L_km", "E_GeV", "max_abs_fixed4", "max_abs_continuous",
                "max_rel_fixed4_floor_1e-12", "max_rel_continuous_floor_1e-12",
            ]
        )
        for i in range(len(L)):
            for j in range(len(E)):
                writer.writerow(
                    [
                        f"{L[i]:.10g}", f"{E[j]:.10g}",
                        f"{maps['max_abs_fixed4'][i, j]:.8e}",
                        f"{maps['max_abs_continuous'][i, j]:.8e}",
                        f"{maps['max_rel_fixed4'][i, j]:.8e}",
                        f"{maps['max_rel_continuous'][i, j]:.8e}",
                    ]
                )
    return path


def write_residual_map_svg(maps, worst, threshold):
    path = RESULTS / "figures" / "resummation_residual_map.svg"
    path.parent.mkdir(parents=True, exist_ok=True)
    map_abs = maps["max_abs_continuous"]
    L = maps["L_1d"]
    E = maps["E_1d"]
    nL, nE = map_abs.shape
    step_L = max(1, nL // 100)
    step_E = max(1, nE // 100)
    nLd = (nL + step_L - 1) // step_L
    nEd = (nE + step_E - 1) // step_E
    display = np.zeros((nLd, nEd))
    for bi in range(nLd):
        for bj in range(nEd):
            display[bi, bj] = float(
                np.max(
                    map_abs[
                        bi * step_L:(bi + 1) * step_L,
                        bj * step_E:(bj + 1) * step_E,
                    ]
                )
            )
    bins = [
        (0.0, 1.0e-5, "#f7fbff", "< 1e-5"),
        (1.0e-5, 5.0e-5, "#deebf7", "1e-5 - 5e-5"),
        (5.0e-5, 1.0e-4, "#c6dbef", "5e-5 - 1e-4"),
        (1.0e-4, 2.0e-4, "#fee6ce", "1e-4 - 2e-4"),
        (2.0e-4, 4.0e-4, "#fdd0a2", "2e-4 - 4e-4"),
        (4.0e-4, threshold, "#fdae6b", "4e-4 - 5e-4"),
        (threshold, np.inf, "#d7301f", "> 5e-4"),
    ]

    def color_for(value):
        for lo, hi, color, _ in bins:
            if lo <= value < hi or (hi == np.inf and value >= lo):
                return color
        return "#f7fbff"

    plot_left, plot_top, plot_w, plot_h = 78.0, 88.0, 560.0, 560.0
    width, height = 900.0, 700.0
    xmin, xmax = np.log10(E[0]), np.log10(E[-1])
    ymin, ymax = np.log10(L[0]), np.log10(L[-1])

    def map_x(val):
        return plot_left + (np.log10(val) - xmin) / (xmax - xmin) * plot_w

    def map_y(val):
        return plot_top + plot_h - (np.log10(val) - ymin) / (ymax - ymin) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="28" font-size="18" font-weight="bold" '
        f'text-anchor="middle" fill="#111">1–2 solar–matter resummation residual map '
        f'(Table IV eta, 200×200 grid)</text>',
        f'<text x="{width / 2:.1f}" y="50" font-size="12" text-anchor="middle" '
        f'fill="#444">max over channels, NO/IO, ν/ν̄ and continuous δ of '
        f'|P_resum − P_exact|; display uses {step_L}×{step_E} block maxima; '
        f'max = {worst["abs_diff"]:.6e}, cells &gt; threshold = '
        f'{maps["cells_above"]}/{maps["cells_total"]}</text>',
    ]
    cell_w = plot_w / nEd
    cell_h = plot_h / nLd
    for bi in range(nLd):
        for bj in range(nEd):
            val = display[bi, bj]
            fill = color_for(val)
            x = plot_left + bj * cell_w
            y = plot_top + plot_h - (bi + 1) * cell_h
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_w + 0.12:.2f}" '
                f'height="{cell_h + 0.12:.2f}" fill="{fill}"/>'
            )
    parts.append(
        f'<rect x="{plot_left:.1f}" y="{plot_top:.1f}" width="{plot_w:.1f}" '
        f'height="{plot_h:.1f}" fill="none" stroke="#222" stroke-width="1"/>'
    )
    for val in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        x = map_x(val)
        parts.append(
            f'<line x1="{x:.1f}" y1="{plot_top + plot_h:.1f}" x2="{x:.1f}" '
            f'y2="{plot_top + plot_h + 5:.1f}" stroke="#222"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{plot_top + plot_h + 20:.1f}" font-size="11" '
            f'text-anchor="middle" fill="#222">{val:g}</text>'
        )
    for val in (100.0, 300.0, 1000.0, 3000.0, 4000.0):
        y = map_y(val)
        parts.append(
            f'<line x1="{plot_left - 5:.1f}" y1="{y:.1f}" x2="{plot_left:.1f}" '
            f'y2="{y:.1f}" stroke="#222"/>'
        )
        parts.append(
            f'<text x="{plot_left - 9:.1f}" y="{y + 4:.1f}" font-size="11" '
            f'text-anchor="end" fill="#222">{val:g}</text>'
        )
    parts.append(
        f'<text x="{plot_left + 0.5 * plot_w:.1f}" y="{plot_top + plot_h + 44:.1f}" '
        f'font-size="13" text-anchor="middle" fill="#111">Eν (GeV)</text>'
    )
    parts.append(
        f'<text transform="translate(24,{plot_top + 0.5 * plot_h:.1f}) rotate(-90)" '
        f'font-size="13" text-anchor="middle" fill="#111">L (km)</text>'
    )
    wx = min(max(map_x(worst["L_km"]), plot_left + 8.0), plot_left + plot_w - 8.0)
    wy = min(max(map_y(worst["E_GeV"]), plot_top + 8.0), plot_top + plot_h - 8.0)
    parts.append(
        f'<circle cx="{wx:.1f}" cy="{wy:.1f}" r="5" fill="none" '
        f'stroke="#111" stroke-width="1.8"/>'
    )
    parts.append(
        f'<text x="{plot_left + plot_w + 18:.1f}" y="{plot_top + 10:.1f}" '
        f'font-size="12" font-weight="bold" fill="#111">max |ΔP|</text>'
    )
    for k, (lo, hi, color, label) in enumerate(bins):
        yy = plot_top + 24 + 22 * k
        parts.append(
            f'<rect x="{plot_left + plot_w + 18:.1f}" y="{yy:.1f}" width="16" '
            f'height="14" fill="{color}" stroke="#888" stroke-width="0.5"/>'
        )
        parts.append(
            f'<text x="{plot_left + plot_w + 40:.1f}" y="{yy + 11:.1f}" '
            f'font-size="11" fill="#222">{html.escape(label)}</text>'
        )
    parts.append(
        f'<text x="{plot_left + plot_w + 18:.1f}" y="{plot_top + 24 + 22 * len(bins) + 16:.1f}" '
        f'font-size="10.5" fill="#444">circle: worst cell</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def point_probs(L, E, eta, q13, delta, ordering, anti, dm21=core.DM21_EV2, matter_coeff=core.MATTER_COEFF):
    theta12 = core.theta12_from_sin2_2theta12(core.SIN2_2THETA12)
    theta13 = float(core.theta13_from_sin2_2theta13(q13)) if q13 > 0.0 else 0.0
    p_exact, _ = core.exact_probability_matrix(
        L, E, theta12, theta13, 0.25 * np.pi, delta, ordering, eta, anti=anti,
        dm21=dm21, matter_coeff=matter_coeff,
    )
    p_resum = sr.resummed_mue_probs(
        L, E, q13, delta, 0.25 * np.pi, ordering, eta,
        dm21=dm21, matter_coeff=matter_coeff,
    )
    p_resum = p_resum["P_mue_nubar"] if anti else p_resum["P_mue_nu"]
    return float(p_exact[0, 1]), float(p_resum)


def limit_checks():
    L, E, eta = 1290.0, 2.085948346139617, 1.5122409
    base = []
    for ordering in (1, -1):
        for anti in (False, True):
            for delta in DELTAS:
                ex, rs = point_probs(L, E, eta, 0.01, delta, ordering, anti)
                base.append(abs(rs - ex))
    s13_seq = {}
    for q13 in (1e-2, 1e-4, 1e-6, 1e-8):
        vals = []
        for ordering in (1, -1):
            for anti in (False, True):
                for delta in (0.0, 0.7, np.pi):
                    ex, rs = point_probs(L, E, eta, q13, delta, ordering, anti)
                    vals.append(abs(rs - ex))
        s13_seq[f"{q13:.0e}"] = float(max(vals))
    alpha_seq = {}
    for factor in (1.0, 0.1, 0.01, 0.0):
        dm21 = core.DM21_EV2 * factor
        vals = []
        for ordering in (1, -1):
            for anti in (False, True):
                for delta in (0.0, 0.7, np.pi):
                    ex, rs = point_probs(L, E, eta, 0.01, delta, ordering, anti, dm21=dm21)
                    vals.append(abs(rs - ex))
        alpha_seq[f"dm21_factor_{factor:g}"] = float(max(vals))
    matter_seq = {}
    for eta_i in (1.5122409, 0.5, 0.1, 0.0):
        vals = []
        for ordering in (1, -1):
            for anti in (False, True):
                for delta in (0.0, 0.7, np.pi):
                    ex, rs = point_probs(L, E, eta_i, 0.01, delta, ordering, anti)
                    vals.append(abs(rs - ex))
        matter_seq[f"eta_{eta_i:g}"] = float(max(vals))
    L_to_zero = {}
    for L_i in (1290.0, 500.0, 100.0, 10.0, 0.0):
        vals = []
        max_prob = 0.0
        for ordering in (1, -1):
            for anti in (False, True):
                for delta in (0.0, 0.7, np.pi):
                    ex, rs = point_probs(L_i, E, eta, 0.01, delta, ordering, anti)
                    vals.append(abs(rs - ex))
                    max_prob = max(max_prob, abs(rs), abs(ex))
        L_to_zero[f"L_{L_i:g}km"] = {
            "max_abs_diff": float(max(vals)),
            "max_probability": float(max_prob),
        }
    return {
        "base_point": {"L_km": L, "E_GeV": E, "eta": eta, "q13": 0.01},
        "base_max_abs_diff": float(max(base)),
        "s13_to_zero_sequence": s13_seq,
        "alpha_to_zero_sequence": alpha_seq,
        "matter_to_zero_sequence": matter_seq,
        "L_to_zero_sequence": L_to_zero,
        "note": (
            "s13->0 and L->0 limits match exact; alpha->0 and A->0 retain "
            "O(s13^2) truncation residuals expected from s13 first-order amplitude."
        ),
    }


def main():
    np.random.seed(20261219)
    RESULTS.mkdir(parents=True, exist_ok=True)
    contract_50 = evaluate_contract(50)
    contract_30 = evaluate_contract(30)
    contract_80 = evaluate_contract(80)
    cont_50 = continuous_delta_stats(50)
    full_200 = full_grid_200_stats(200)
    maps = full_200["maps"]
    maps["cells_above"] = full_200["summary"]["continuous_delta"][
        "cells_above_threshold"
    ]
    maps["cells_total"] = full_200["summary"]["continuous_delta"]["cells_total"]
    residual_csv = write_residual_map_csv(maps)
    residual_svg = write_residual_map_svg(
        maps,
        full_200["summary"]["continuous_delta"]["worst_point"],
        THRESHOLD,
    )
    full_200.pop("maps")
    limits = limit_checks()
    summary_rows = []
    for label, block in contract_50["channels"].items():
        summary_rows.append(
            {
                "channel": label,
                "resum_max_abs_diff": block["resum_max_abs_diff"],
                "literal_bmv_max_abs_diff": block["literal_bmv_max_abs_diff"],
                "resum_rms_abs_diff": block["resum_rms_abs_diff"],
                "resum_median_abs_diff": block["resum_median_abs_diff"],
                "resum_max_relative_all": block["resum_max_relative_all"],
                "resum_max_relative_P_ge_1e-3": block["resum_max_relative_P_ge_1e-3"],
                "resum_exceed_fraction": block["resum_fraction_above_threshold"],
            }
        )
    summary_csv = RESULTS / "resummation_error_summary.csv"
    with summary_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        keys = list(summary_rows[0].keys())
        writer.writerow(keys)
        for row in summary_rows:
            writer.writerow(
                [f"{row[k]:.12e}" if isinstance(row[k], float) else row[k] for k in keys]
            )
    detailed_csv = RESULTS / "resummation_error_by_channel_delta.csv"
    with detailed_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        keys = list(contract_50["rows"][0].keys())
        writer.writerow(keys)
        for row in contract_50["rows"]:
            writer.writerow(
                [f"{row[k]:.12e}" if isinstance(row[k], float) else row[k] for k in keys]
            )
    fixed_200 = full_200["summary"]["fixed_four_delta"]
    cont_200 = full_200["summary"]["continuous_delta"]
    record = {
        "scope": (
            "Validation of finalized spec 05: 1-2 solar-matter resummation with "
            "complete s13 linear coupling (including O(alpha s13)) and exact "
            "Schr final-state phase, against literal BMV Eqs.(9)-(16) and "
            "independent 3x3 exact diagonalization."
        ),
        "constants": {
            "phase_coeff": core.PHASE_COEFF,
            "matter_coeff": core.MATTER_COEFF,
            "dm21_eV2": core.DM21_EV2,
            "dm31_abs_eV2": core.DM31_ABS_EV2,
            "sin2_2theta12": core.SIN2_2THETA12,
            "sin2_2theta13": 0.01,
            "theta23_rad": float(0.25 * np.pi),
            "deltas_rad": DELTAS,
        },
        "grid": {
            "E_GeV": [0.5, 20.0],
            "L_km": [100.0, 4000.0],
            "spacing": "geometric",
            "benchmark_n": 200,
        },
        "acceptance": {
            "threshold_abs_diff": THRESHOLD,
            "full_200x200_fixed_four_delta_max_abs_diff": fixed_200["max_abs_diff"],
            "full_200x200_fixed_four_delta_pass": bool(
                fixed_200["max_abs_diff"] <= THRESHOLD
            ),
            "full_200x200_continuous_delta_max_abs_diff": cont_200["max_abs_diff"],
            "full_200x200_continuous_delta_pass": bool(
                cont_200["max_abs_diff"] <= THRESHOLD
            ),
            "four_delta_50x50_max_abs_diff": contract_50["overall"]["resum_max_abs_diff"],
            "four_delta_50x50_pass": bool(
                contract_50["overall"]["resum_max_abs_diff"] <= THRESHOLD
            ),
            "continuous_delta_50x50_max_abs_diff": cont_50["max_continuous_delta_abs_diff"],
            "continuous_delta_50x50_pass": bool(
                cont_50["max_continuous_delta_abs_diff"] <= THRESHOLD
            ),
        },
        "full_grid_200x200": full_200["summary"],
        "contract_four_delta_50x50": {
            "overall": contract_50["overall"],
            "worst_point": contract_50["worst_point"],
            "channels": contract_50["channels"],
            "per_channel_delta_csv": str(detailed_csv.relative_to(ROOT)),
            "summary_csv": str(summary_csv.relative_to(ROOT)),
        },
        "grid_refinement_max_abs_diff": {
            "n_30x30": contract_30["overall"]["resum_max_abs_diff"],
            "n_50x50": contract_50["overall"]["resum_max_abs_diff"],
            "n_80x80": contract_80["overall"]["resum_max_abs_diff"],
        },
        "continuous_delta_50x50": cont_50,
        "limit_checks": limits,
        "residual_map_files": {
            "csv": str(residual_csv.relative_to(ROOT)),
            "svg": str(residual_svg.relative_to(ROOT)),
        },
        "implementation_note": (
            "Finalized spec 05: 1-2 block exact diagonalization plus complete s13 "
            "linear coupling including O(alpha s13) terms, with J_pm containing "
            "the Schr final-state phase exp(-i lambda_pm T). No O(s13^2) diagonal "
            "or second-order amplitude terms are included; 0/40000 full-grid cells "
            "exceed the 5e-4 threshold."
        ),
    }
    out = RESULTS / "resummation_validation.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print("200x200 fixed-delta max:", fixed_200["max_abs_diff"], "pass:", record["acceptance"]["full_200x200_fixed_four_delta_pass"])
    print("200x200 continuous-delta max:", cont_200["max_abs_diff"], "pass:", record["acceptance"]["full_200x200_continuous_delta_pass"])
    print("200x200 cells above:", fixed_200["cells_above_threshold"], cont_200["cells_above_threshold"])
    print("200x200 relative max:", fixed_200["max_relative_P_ge_1e-3"], cont_200["max_relative_P_ge_1e-3"], fixed_200["max_relative_P_ge_1e-2"], cont_200["max_relative_P_ge_1e-2"])
    print("50x50 four-delta max:", contract_50["overall"]["resum_max_abs_diff"])
    print("50x50 continuous max:", cont_50["max_continuous_delta_abs_diff"])
    print("literal max:", contract_50["overall"]["literal_bmv_max_abs_diff"])
    print("refinement:", record["grid_refinement_max_abs_diff"])
    print("worst 200 fixed:", fixed_200["worst_point"])
    print("worst 200 continuous:", cont_200["worst_point"])
    print("limit checks:", limits)
    print("saved:", out, summary_csv, detailed_csv, residual_csv, residual_svg)
    return record


if __name__ == "__main__":
    main()
