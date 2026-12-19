from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import bmv_core as core

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

DM21_REF = core.DM21_EV2
DM31 = core.DM31_ABS_EV2
SIN2_2TH12 = core.SIN2_2THETA12
SIN2TH12 = np.sqrt(SIN2_2TH12)
ALPHA = DM21_REF / DM31
THETA23_MAX = 0.25 * np.pi

TABLE_II_BASELINES = [300.0, 730.0, 1290.0, 1770.0, 2100.0, 2600.0, 2900.0]
TABLE_II_PAPER_ENERGIES = [0.73, 1.77, 3.13, 4.29, 5.12, 6.34, 7.03]


def energy_for_phase(L_km, phase_rad):
    return float(core.PHASE_COEFF * DM31 * float(L_km) / float(phase_rad))


def phase_for_LE(L_km, E_GeV):
    return float(core.PHASE_COEFF * DM31 * float(L_km) / float(E_GeV))


def baseline_for_energy(E_GeV, phase_rad):
    return float(float(E_GeV) * float(phase_rad) / (core.PHASE_COEFF * DM31))


def f_fbar_g(phase_rad, ahat):
    phase = float(phase_rad)
    a = float(ahat)
    f = phase * np.sinc((1.0 - a) * phase / np.pi)
    fb = phase * np.sinc((1.0 + a) * phase / np.pi)
    g = phase * np.sinc(a * phase / np.pi)
    return float(f), float(fb), float(g)


def threshold_qmin(L_km, phase_rad, dm21=DM21_REF, sin2_2theta23=1.0):
    if not (0.0 < sin2_2theta23 <= 1.0):
        raise ValueError(f"sin^2(2theta23) outside (0,1]: {sin2_2theta23}")
    E_GeV = energy_for_phase(L_km, phase_rad)
    eta = float(core.eta_from_table_iv(float(L_km)))
    ahat = float(core.MATTER_COEFF * eta * E_GeV / DM31)
    f, fb, g = f_fbar_g(phase_rad, ahat)
    if abs(sin2_2theta23 - 1.0) <= 1e-15:
        cot_theta23 = 1.0
    else:
        theta23 = 0.5 * np.arcsin(np.sqrt(sin2_2theta23))
        cot_theta23 = float(1.0 / np.tan(theta23))
    alpha = float(dm21) / DM31
    xmin = 2.0 * alpha * cot_theta23 * SIN2TH12 * g / (f - fb)
    qmin = xmin * xmin
    return {
        "L_km": float(L_km),
        "phase_rad": float(phase_rad),
        "E_GeV": float(E_GeV),
        "eta_table_iv": float(eta),
        "ahat": float(ahat),
        "f": float(f),
        "fbar": float(fb),
        "g": float(g),
        "f_minus_fbar": float(f - fb),
        "dm21_eV2": float(dm21),
        "sin2_2theta23": float(sin2_2theta23),
        "q_min": float(qmin),
        "x_min": float(abs(xmin)),
    }


def threshold_curve(phase_rad, L_min, n_points=801, dm21=DM21_REF):
    L = np.linspace(float(L_min), 4000.0, n_points)
    rows = []
    for value in L:
        point = threshold_qmin(float(value), phase_rad, dm21=dm21)
        rows.append(
            {
                "phase_rad": float(phase_rad),
                "L_km": float(value),
                "E_GeV": point["E_GeV"],
                "eta_table_iv": point["eta_table_iv"],
                "ahat": point["ahat"],
                "f": point["f"],
                "fbar": point["fbar"],
                "g": point["g"],
                "q_min": point["q_min"],
            }
        )
    return rows


def minimum_threshold_for_phase(phase_rad, L_low, L_high=4000.0, n_scan=20001):
    L_values = np.linspace(float(L_low), float(L_high), n_scan)
    best = None
    for value in L_values:
        point = threshold_qmin(float(value), phase_rad)
        if best is None or point["q_min"] < best["q_min"]:
            best = point
    return best


def find_L_for_q(q_target, phase_rad, dm21=DM21_REF):
    L_lo = energy_for_phase(206.0, phase_rad)
    L_hi = 4000.0
    lo = max(1.0, 0.5 * np.pi * 0.5 / (core.PHASE_COEFF * DM31))
    hi = L_hi
    f_lo = threshold_qmin(lo, phase_rad, dm21=dm21)["q_min"] - q_target
    f_hi = threshold_qmin(hi, phase_rad, dm21=dm21)["q_min"] - q_target
    if f_lo * f_hi > 0.0:
        values = np.linspace(lo, hi, 20000)
        qvals = np.array([threshold_qmin(float(v), phase_rad, dm21=dm21)["q_min"] for v in values])
        for i in range(len(values) - 1):
            if (qvals[i] - q_target) * (qvals[i + 1] - q_target) <= 0.0:
                a, b = values[i], values[i + 1]
                fa = qvals[i] - q_target
                for _ in range(80):
                    mid = 0.5 * (a + b)
                    fm = threshold_qmin(float(mid), phase_rad, dm21=dm21)["q_min"] - q_target
                    if fa * fm <= 0.0:
                        b = mid
                    else:
                        a = mid
                        fa = fm
                root = 0.5 * (a + b)
                return {
                    "L_km": float(root),
                    "E_GeV": energy_for_phase(root, phase_rad),
                    "residual_q": float(threshold_qmin(float(root), phase_rad, dm21=dm21)["q_min"] - q_target),
                }
        raise RuntimeError(f"no sign change found for q_target={q_target}")
    a, b = lo, hi
    fa = f_lo
    for _ in range(80):
        mid = 0.5 * (a + b)
        fm = threshold_qmin(float(mid), phase_rad, dm21=dm21)["q_min"] - q_target
        if fa * fm <= 0.0:
            b = mid
        else:
            a = mid
            fa = fm
    root = 0.5 * (a + b)
    return {
        "L_km": float(root),
        "E_GeV": energy_for_phase(root, phase_rad),
        "residual_q": float(threshold_qmin(float(root), phase_rad, dm21=dm21)["q_min"] - q_target),
    }


def threshold_summary():
    phase_half = 0.5 * np.pi
    phase_three = 1.5 * np.pi
    L_1290 = 1290.0
    L_2600 = 2600.0
    p_1290_5 = threshold_qmin(L_1290, phase_half, dm21=5e-5)
    p_1290_10 = threshold_qmin(L_1290, phase_half, dm21=1e-4)
    p_2600_5 = threshold_qmin(L_2600, phase_half, dm21=5e-5)
    p_2600_10 = threshold_qmin(L_2600, phase_half, dm21=1e-4)
    p_3half_1290_5 = threshold_qmin(L_1290, phase_three, dm21=5e-5)
    p_3half_1290_10 = threshold_qmin(L_1290, phase_three, dm21=1e-4)
    L_min_pi2 = baseline_for_energy(0.5, phase_half)
    L_min_3pi2 = baseline_for_energy(0.5, phase_three)
    min_3half = minimum_threshold_for_phase(phase_three, L_min_3pi2, 4000.0)
    min_3half_10 = dict(min_3half)
    min_3half_10["q_min"] = 4.0 * min_3half["q_min"]
    min_3half_10["dm21_eV2"] = 1e-4
    min_L_5 = find_L_for_q(0.01, phase_half, dm21=5e-5)
    min_L_10 = find_L_for_q(0.01, phase_half, dm21=1e-4)
    scaled_curve_pi2 = threshold_curve(phase_half, L_min_pi2)
    scaled_curve_3pi2 = threshold_curve(phase_three, L_min_3pi2)
    return {
        "definition": (
            "Eq. (30): x > 2 y g/(f - fbar), with x=sin(theta23) sin(2 theta13), "
            "y=alpha cos(theta23) sin(2 theta12), alpha=dm21/dm31, at Delta=(n-1/2)pi; "
            "Table IV eta(L) linear interpolation and sin^2(2theta12)=0.8, sin^2(2theta23)=1 unless stated."
        ),
        "delta_pi_over_2": {
            "L_1290_dm21_5e-5": p_1290_5,
            "L_1290_dm21_1e-4": p_1290_10,
            "L_2600_dm21_5e-5": p_2600_5,
            "L_2600_dm21_1e-4": p_2600_10,
            "L_where_qmin_0p01_dm21_5e-5": min_L_5,
            "L_where_qmin_0p01_dm21_1e-4": min_L_10,
            "paper_claims": {
                "L_1290_q_gt_0p01_for_5e-5": 0.01,
                "L_1290_q_gt_0p04_for_1e-4": 0.04,
                "L_2600_q_about_0p002_for_5e-5": 0.002,
                "L_2600_q_about_0p008_for_1e-4": 0.008,
                "L_gt_2000_for_1e-4_q_0p01": 2000.0,
            },
            "reproduction_vs_paper": {
                "L_1290_5e-5": {
                    "paper_rounded": 0.01,
                    "reproduced": p_1290_5["q_min"],
                    "relative_difference": (0.01 - p_1290_5["q_min"]) / 0.01,
                },
                "L_1290_1e-4": {
                    "paper_rounded": 0.04,
                    "reproduced": p_1290_10["q_min"],
                    "relative_difference": (0.04 - p_1290_10["q_min"]) / 0.04,
                },
                "L_2600_5e-5": {
                    "paper_rounded": 0.002,
                    "reproduced": p_2600_5["q_min"],
                    "relative_difference": (0.002 - p_2600_5["q_min"]) / 0.002,
                },
                "L_2600_1e-4": {
                    "paper_rounded": 0.008,
                    "reproduced": p_2600_10["q_min"],
                    "relative_difference": (0.008 - p_2600_10["q_min"]) / 0.008,
                },
                "L_gt_2000_for_1e-4_q_0p01": {
                    "paper_claim": "L > 2000 km needed",
                    "reproduced_L_km": min_L_10["L_km"],
                    "consistent": bool(min_L_10["L_km"] > 2000.0),
                },
            },
        },
        "delta_3pi_over_2": {
            "L_1290_dm21_5e-5": p_3half_1290_5,
            "L_1290_dm21_1e-4": p_3half_1290_10,
            "minimum_in_0p5GeV_to_4000km_dm21_5e-5": min_3half,
            "minimum_scaled_to_dm21_1e-4": min_3half_10,
            "paper_claims": {
                "q_must_exceed_about_0p25_for_5e-5": 0.25,
                "most_optimistic_q_about_0p06_for_1e-4": 0.06,
            },
            "reproduction_vs_paper": {
                "minimum_5e-5": {
                    "paper_rounded": 0.25,
                    "reproduced": min_3half["q_min"],
                    "consistent_with_about_0p25": bool(
                        abs(min_3half["q_min"] - 0.25) / 0.25 <= 0.05
                    ),
                },
                "minimum_scaled_to_1e-4": {
                    "paper_rounded": 0.06,
                    "reproduced": min_3half_10["q_min"],
                    "consistent_with_about_0p06": bool(
                        abs(min_3half_10["q_min"] - 0.06) / 0.06 <= 0.1
                    ),
                    "note": "discrepancy factor ~16; paper p.16 also prints dm32^2 where context indicates dm21^2",
                },
            },
        },
        "curves": {
            "delta_pi_over_2": scaled_curve_pi2,
            "delta_3pi_over_2": scaled_curve_3pi2,
        },
    }


def table_ii_summary():
    rows = []
    for L_km, paper_E in zip(TABLE_II_BASELINES, TABLE_II_PAPER_ENERGIES):
        E_calc = energy_for_phase(L_km, 0.5 * np.pi)
        difference = E_calc - paper_E
        rows.append(
            {
                "L_km": float(L_km),
                "paper_E_GeV": float(paper_E),
                "E_from_eq6_GeV": float(E_calc),
                "difference_GeV": float(difference),
                "relative_difference": float(abs(difference) / paper_E),
                "consistent_with_rounding_to_0p01": bool(abs(difference) <= 0.005 + 1e-12),
            }
        )
    return {
        "phase": "Delta=pi/2",
        "rows": rows,
        "max_abs_difference_GeV": max(abs(r["difference_GeV"]) for r in rows),
    }


def _probs_at(core_func, L_km, E_GeV, eta, q13, delta, ordering, theta23):
    analytic = core.analytic_mue_probs(L_km, E_GeV, q13, delta, theta23, ordering, eta)
    theta13 = float(core.theta13_from_sin2_2theta13(q13))
    theta12 = float(core.theta12_from_sin2_2theta12(SIN2_2TH12))
    p_nu, _ = core.exact_probability_matrix(
        L_km, E_GeV, theta12, theta13, theta23, delta, ordering, eta, anti=False
    )
    p_nb, _ = core.exact_probability_matrix(
        L_km, E_GeV, theta12, theta13, theta23, delta, ordering, eta, anti=True
    )
    return {
        "analytic_P_nu": float(analytic["P_mue_nu"]),
        "analytic_P_nubar": float(analytic["P_mue_nubar"]),
        "exact_P_nu": float(p_nu[0, 1]),
        "exact_P_nubar": float(p_nb[0, 1]),
    }


def second_measurement_summary():
    L_km = 1290.0
    E1 = energy_for_phase(L_km, 0.5 * np.pi)
    E2 = energy_for_phase(L_km, np.pi)
    eta = float(core.eta_from_table_iv(L_km))
    q13 = 0.01
    theta23 = THETA23_MAX
    deltas = np.linspace(0.0, 2.0 * np.pi, 361)
    analytic_nu = []
    analytic_nb = []
    theta12 = float(core.theta12_from_sin2_2theta12(SIN2_2TH12))
    theta13 = float(core.theta13_from_sin2_2theta13(q13))
    for delta in deltas:
        a = core.analytic_mue_probs(L_km, E2, q13, delta, theta23, 1, eta)
        analytic_nu.append(float(a["P_mue_nu"]))
        analytic_nb.append(float(a["P_mue_nubar"]))
    analytic_nu = np.array(analytic_nu)
    analytic_nb = np.array(analytic_nb)
    exact_nu = []
    exact_nb = []
    for delta in deltas:
        pn, _ = core.exact_probability_matrix(
            L_km, E2, theta12, theta13, theta23, float(delta), 1, eta, anti=False
        )
        pnb, _ = core.exact_probability_matrix(
            L_km, E2, theta12, theta13, theta23, float(delta), 1, eta, anti=True
        )
        exact_nu.append(float(pn[0, 1]))
        exact_nb.append(float(pnb[0, 1]))
    exact_nu = np.array(exact_nu)
    exact_nb = np.array(exact_nb)
    delta_test = 0.25 * np.pi
    delta_partner = 0.75 * np.pi
    truth = _probs_at(core, L_km, E1, eta, q13, delta_test, 1, theta23)
    partner = _probs_at(core, L_km, E1, eta, q13, delta_partner, 1, theta23)
    truth_second = _probs_at(core, L_km, E2, eta, q13, delta_test, 1, theta23)
    partner_second = _probs_at(core, L_km, E2, eta, q13, delta_partner, 1, theta23)
    analytic_symmetry_nu = float(np.max(np.abs(analytic_nu - analytic_nu[::-1])))
    analytic_symmetry_nb = float(np.max(np.abs(analytic_nb - analytic_nb[::-1])))
    second_analytic_diff = float(
        max(
            abs(truth_second["analytic_P_nu"] - partner_second["analytic_P_nu"]),
            abs(truth_second["analytic_P_nubar"] - partner_second["analytic_P_nubar"]),
        )
    )
    second_exact_diff = float(
        max(
            abs(truth_second["exact_P_nu"] - partner_second["exact_P_nu"]),
            abs(truth_second["exact_P_nubar"] - partner_second["exact_P_nubar"]),
        )
    )
    pair_diff_grid = np.maximum(
        np.abs(analytic_nu - np.interp((np.pi - deltas) % (2 * np.pi), deltas, analytic_nu)),
        np.abs(analytic_nb - np.interp((np.pi - deltas) % (2 * np.pi), deltas, analytic_nb)),
    )
    return {
        "L_km": float(L_km),
        "Delta1": "pi/2",
        "Delta2": "pi",
        "E1_GeV": float(E1),
        "E2_GeV": float(E2),
        "eta": float(eta),
        "q13": float(q13),
        "theta23_rad": float(theta23),
        "analytic_only_cos_delta_check": {
            "delta_grid_points": int(deltas.size),
            "max_abs_P_nu_delta_vs_2pi_minus_delta": analytic_symmetry_nu,
            "max_abs_P_nubar_delta_vs_2pi_minus_delta": analytic_symmetry_nb,
        },
        "first_measurement_pair": {
            "delta": float(delta_test),
            "delta_partner": float(delta_partner),
            "truth": truth,
            "partner": partner,
            "analytic_max_abs_diff_nu_nubar": float(
                max(
                    abs(truth["analytic_P_nu"] - partner["analytic_P_nu"]),
                    abs(truth["analytic_P_nubar"] - partner["analytic_P_nubar"]),
                )
            ),
            "exact_max_abs_diff_nu_nubar": float(
                max(
                    abs(truth["exact_P_nu"] - partner["exact_P_nu"]),
                    abs(truth["exact_P_nubar"] - partner["exact_P_nubar"]),
                )
            ),
        },
        "second_measurement_pair": {
            "truth": truth_second,
            "partner": partner_second,
            "analytic_max_abs_diff_nu_nubar": second_analytic_diff,
            "exact_max_abs_diff_nu_nubar": second_exact_diff,
        },
        "second_measurement_curve": {
            "delta_rad": [float(v) for v in deltas],
            "analytic_P_nu": [float(v) for v in analytic_nu],
            "analytic_P_nubar": [float(v) for v in analytic_nb],
            "exact_P_nu": [float(v) for v in exact_nu],
            "exact_P_nubar": [float(v) for v in exact_nb],
        },
        "analytic_vs_exact_max_abs_second_measurement": {
            "P_nu": float(np.max(np.abs(analytic_nu - exact_nu))),
            "P_nubar": float(np.max(np.abs(analytic_nb - exact_nb))),
        },
        "pair_separation_grid": {
            "min_abs_P_nu_nubar_over_delta": float(np.min(pair_diff_grid)),
            "max_abs_P_nu_nubar_over_delta": float(np.max(pair_diff_grid)),
        },
    }


def write_curves_csv(curves):
    path = RESULTS / "configuration_threshold_curves.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["phase_rad", "L_km", "E_GeV", "eta_table_iv", "ahat", "f", "fbar", "g", "q_min_scaled"]
        )
        for phase_key in ("delta_pi_over_2", "delta_3pi_over_2"):
            for row in curves[phase_key]:
                writer.writerow(
                    [
                        f"{row['phase_rad']:.12g}",
                        f"{row['L_km']:.8g}",
                        f"{row['E_GeV']:.12g}",
                        f"{row['eta_table_iv']:.10g}",
                        f"{row['ahat']:.10g}",
                        f"{row['f']:.12g}",
                        f"{row['fbar']:.12g}",
                        f"{row['g']:.12g}",
                        f"{row['q_min']:.12e}",
                    ]
                )
    return path


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    thresholds = threshold_summary()
    curves = thresholds.pop("curves")
    threshold_csv = write_curves_csv(curves)
    table_ii = table_ii_summary()
    second = second_measurement_summary()
    curve_json = {
        "delta_pi_over_2": [
            {"L_km": row["L_km"], "E_GeV": row["E_GeV"], "q_min_scaled": row["q_min"]}
            for row in curves["delta_pi_over_2"]
        ],
        "delta_3pi_over_2": [
            {"L_km": row["L_km"], "E_GeV": row["E_GeV"], "q_min_scaled": row["q_min"]}
            for row in curves["delta_3pi_over_2"]
        ],
    }
    record = {
        "scope": (
            "Probability-level reproduction of experimental-configuration criteria in "
            "BMV 2002 Sec. III: Eq. (30) sgn(dm31^2) non-overlap threshold, Fig. 5, "
            "Table II Delta=pi/2 energies, and Scenario A second measurement at Delta2=pi."
        ),
        "inputs": {
            "phase_coeff": core.PHASE_COEFF,
            "matter_coeff": core.MATTER_COEFF,
            "dm21_eV2": core.DM21_EV2,
            "dm31_abs_eV2": core.DM31_ABS_EV2,
            "sin2_2theta12": core.SIN2_2THETA12,
            "sin2_2theta23_default": 1.0,
            "theta23_default_rad": float(THETA23_MAX),
            "density_model": "Table IV linear interpolation eta(L); PREM not used in analytic threshold",
        },
        "eq30_thresholds": thresholds,
        "fig5_curves": curve_json,
        "table_ii_delta_pi_over_2": table_ii,
        "scenario_a_second_measurement": second,
        "files": {
            "threshold_csv": str(threshold_csv.relative_to(ROOT)),
        },
    }
    out = RESULTS / "configuration_criteria.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    p1290 = thresholds["delta_pi_over_2"]["L_1290_dm21_5e-5"]
    p1290b = thresholds["delta_pi_over_2"]["L_1290_dm21_1e-4"]
    m3 = thresholds["delta_3pi_over_2"]["minimum_in_0p5GeV_to_4000km_dm21_5e-5"]
    m3b = thresholds["delta_3pi_over_2"]["minimum_scaled_to_dm21_1e-4"]
    print("Eq30 L=1290 qmin(5e-5,1e-4):", p1290["q_min"], p1290b["q_min"])
    print("L_min for q=0.01 (5e-5,1e-4):", thresholds["delta_pi_over_2"]["L_where_qmin_0p01_dm21_5e-5"]["L_km"], thresholds["delta_pi_over_2"]["L_where_qmin_0p01_dm21_1e-4"]["L_km"])
    print("3pi/2 minimum qmin:", m3["L_km"], m3["q_min"], "scaled 1e-4:", m3b["q_min"])
    print("Table II max diff:", table_ii["max_abs_difference_GeV"])
    print("Second-measurement separation analytic/exact:", second["second_measurement_pair"]["analytic_max_abs_diff_nu_nubar"], second["second_measurement_pair"]["exact_max_abs_diff_nu_nubar"])
    print("saved:", out)
    return record


if __name__ == "__main__":
    main()
