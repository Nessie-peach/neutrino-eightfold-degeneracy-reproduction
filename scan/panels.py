from __future__ import annotations

import numpy as np

from inversion import (
    analytic_branch_roots,
    deduplicate_branch_solutions,
    refine_exact_root,
)
from physics import (
    ABS_DM31,
    PHASE_CONSTANT,
    analytic_pair,
    angular_distance,
    branch_list,
    canonical_delta,
    eta_table,
    exact_pair,
    theta23_pair,
)

ETA_1290 = eta_table(1290.0)
ETA_730 = eta_table(730.0)


def branch_theta23(sin2_2theta23: float, label: str) -> float:
    lower, upper = theta23_pair(sin2_2theta23)
    maximal = abs(upper - lower) < 1e-12
    if maximal:
        if label not in ("maximal", "lower", "upper"):
            raise ValueError(f"unknown octant label {label}")
        return lower
    if label == "lower":
        return lower
    if label == "upper":
        return upper
    raise ValueError(f"unknown octant label {label}")


def _panel(
    figure: str,
    panel: str,
    mechanism: str,
    L_km: float,
    eta: float,
    delta_phase: float,
    E_label: float,
    sin2_2theta23: float,
    q_curves: list[tuple[str, int, str, float]],
    pair: dict,
) -> dict:
    E_derived = float(PHASE_CONSTANT * ABS_DM31 * L_km / delta_phase)
    curves = []
    for series_label, ordering, theta_label, q_value in q_curves:
        curves.append(
            {
                "series_label": series_label,
                "ordering": int(ordering),
                "ordering_label": "NO" if ordering == 1 else "IO",
                "theta23_label": theta_label,
                "theta23_radians": branch_theta23(sin2_2theta23, theta_label),
                "q": float(q_value),
            }
        )
    return {
        "figure": figure,
        "panel": panel,
        "mechanism": mechanism,
        "L_km": float(L_km),
        "eta": float(eta),
        "delta_phase_radians": float(delta_phase),
        "E_label_GeV": float(E_label),
        "E_GeV": E_derived,
        "sin2_2theta23": float(sin2_2theta23),
        "q_curves": curves,
        "pair": pair,
    }


def panel_specs() -> list[dict]:
    theta_low, theta_up = theta23_pair(0.9)
    specs = []

    fig2_common = dict(
        figure="Fig.2",
        mechanism="cp_phase_theta13",
        L_km=1290.0,
        eta=ETA_1290,
        sin2_2theta23=1.0,
    )
    specs.append(
        _panel(
            **fig2_common,
            panel="a",
            delta_phase=3.0 * np.pi / 4.0,
            E_label=2.09,
            q_curves=[
                ("NO, sin^2 2theta13=0.01", 1, "maximal", 0.01),
                ("NO, sin^2 2theta13=0.00298", 1, "maximal", 0.00298),
            ],
            pair={
                "target": {"ordering": 1, "branch_label": "maximal", "q": 0.01, "delta_radians": 0.0, "delta_expr": "0"},
                "partner": {"ordering": 1, "branch_label": "maximal"},
                "published_partner": {
                    "q": 0.00298,
                    "delta_radians": 1.48 * np.pi,
                    "delta_expr": "1.48 pi",
                    "source": "Sec. II.C text: (0.01, 0) matched to (0.00298, 1.48 pi)",
                },
            },
        )
    )
    specs.append(
        _panel(
            **fig2_common,
            panel="b",
            delta_phase=np.pi / 2.0,
            E_label=3.13,
            q_curves=[
                ("NO, sin^2 2theta13=0.01", 1, "maximal", 0.01),
                ("NO, sin^2 2theta13=0.00298", 1, "maximal", 0.00298),
            ],
            pair={
                "target": {"ordering": 1, "branch_label": "maximal", "q": 0.01, "delta_radians": 0.0, "delta_expr": "0"},
                "partner": {"ordering": 1, "branch_label": "maximal"},
                "published_partner": {
                    "q": 0.01,
                    "delta_radians": np.pi,
                    "delta_expr": "pi",
                    "source": "Fig.2b caption Case (ii): (delta, pi-delta) with delta=0 mapped to pi",
                },
            },
        )
    )
    specs.append(
        _panel(
            **fig2_common,
            panel="c",
            delta_phase=np.pi,
            E_label=1.565,
            q_curves=[
                ("NO, sin^2 2theta13=0.01", 1, "maximal", 0.01),
                ("NO, sin^2 2theta13=0.00298", 1, "maximal", 0.00298),
            ],
            pair={
                "target": {
                    "ordering": 1,
                    "branch_label": "maximal",
                    "q": 0.01,
                    "delta_radians": np.pi / 2.0,
                    "delta_expr": "pi/2",
                },
                "partner": {"ordering": 1, "branch_label": "maximal"},
                "published_partner": {
                    "q": 0.01,
                    "delta_radians": 3.0 * np.pi / 2.0,
                    "delta_expr": "3 pi/2",
                    "source": "Fig.2c caption Case (iii): (delta, 2pi-delta) with delta=pi/2 mapped to 3pi/2",
                },
            },
        )
    )

    fig3_common = dict(
        figure="Fig.3",
        mechanism="mass_ordering",
        L_km=730.0,
        eta=ETA_730,
        sin2_2theta23=1.0,
    )
    fig3_configs = [
        ("a", np.pi / 4.0, 3.54, 0.0138, 4.0 * np.pi / 3.0, "4 pi/3", "Sec. II.D text: NO (0.01, 0) matched to IO (0.0138, 4pi/3)"),
        ("b", np.pi / 2.0, 1.77, 0.0106, np.pi / 2.0, "pi/2", "Sec. II.D text: delta prime = pi/2 when delta = 0 (Fig.3b); IO q label 0.0106"),
        (
            "c",
            np.pi,
            0.885,
            0.01,
            np.pi / 2.0,
            "pi/2",
            "Fig.3c labels IO q=0.01 and delta=pi/2, 3pi/2; target NO delta=pi/2, nearest printed label selected (delta labels rounded)",
        ),
    ]
    for panel, delta_phase, E_label, q_io, pub_delta, pub_delta_expr, source in fig3_configs:
        specs.append(
            _panel(
                **fig3_common,
                panel=panel,
                delta_phase=delta_phase,
                E_label=E_label,
                q_curves=[
                    ("NO, sin^2 2theta13=0.01", 1, "maximal", 0.01),
                    (f"IO, sin^2 2theta13={q_io:g}", -1, "maximal", q_io),
                ],
                pair={
                    "target": {
                        "ordering": 1,
                        "branch_label": "maximal",
                        "q": 0.01,
                        "delta_radians": np.pi / 2.0 if panel == "c" else 0.0,
                        "delta_expr": "pi/2" if panel == "c" else "0",
                    },
                    "partner": {"ordering": -1, "branch_label": "maximal"},
                    "published_partner": {
                        "q": q_io,
                        "delta_radians": pub_delta,
                        "delta_expr": pub_delta_expr,
                        "source": source,
                    },
                },
            )
        )

    fig4_common = dict(
        figure="Fig.4",
        mechanism="theta23_octant",
        L_km=1290.0,
        eta=ETA_1290,
        sin2_2theta23=0.9,
    )
    fig4_configs = [
        (
            "a",
            3.0 * np.pi / 4.0,
            2.09,
            0.00107,
            4.0 * np.pi / 3.0,
            "4 pi/3",
            "Sec. II.E text: lower (0.01, sin theta23=0.585, delta=0) matched to upper (0.00107, sin theta23=0.811, delta=4pi/3)",
        ),
        (
            "b",
            np.pi / 2.0,
            3.13,
            0.0055,
            None,
            None,
            "Fig.4b printed q label 0.0055; partner delta not printed explicitly, selected by q proximity",
        ),
        (
            "c",
            np.pi,
            1.565,
            0.013,
            None,
            None,
            "Fig.4c printed q label 0.013; partner delta not printed explicitly, selected by q proximity",
        ),
    ]
    for panel, delta_phase, E_label, q_up, pub_delta, pub_delta_expr, source in fig4_configs:
        specs.append(
            _panel(
                **fig4_common,
                panel=panel,
                delta_phase=delta_phase,
                E_label=E_label,
                q_curves=[
                    ("NO, lower octant, sin^2 2theta13=0.01", 1, "lower", 0.01),
                    (f"NO, upper octant, sin^2 2theta13={q_up:g}", 1, "upper", q_up),
                ],
                pair={
                    "target": {
                        "ordering": 1,
                        "branch_label": "lower",
                        "q": 0.01,
                        "delta_radians": np.pi / 2.0 if panel == "c" else 0.0,
                        "delta_expr": "pi/2" if panel == "c" else "0",
                    },
                    "partner": {"ordering": 1, "branch_label": "upper"},
                    "published_partner": {
                        "q": q_up,
                        "delta_radians": pub_delta,
                        "delta_expr": pub_delta_expr,
                        "source": source,
                    },
                },
            )
        )
    return specs


def _partner_distance(candidate: dict, published: dict | None) -> float:
    if published is None:
        return 0.0
    q_distance = abs(candidate["q"] - published["q"])
    if published.get("delta_radians") is None:
        return q_distance
    return q_distance + angular_distance(candidate["delta_radians"], published["delta_radians"])


def evaluate_panel_pair(spec: dict, q_lo: float = 0.0, q_hi: float = 0.1) -> dict:
    L_km = spec["L_km"]
    E_GeV = spec["E_GeV"]
    eta = spec["eta"]
    sin2_2theta23 = spec["sin2_2theta23"]
    pair_spec = spec["pair"]
    target_spec = pair_spec["target"]
    partner_spec = pair_spec["partner"]
    published = pair_spec["published_partner"]
    theta23_target = branch_theta23(sin2_2theta23, target_spec["branch_label"])
    theta23_partner = branch_theta23(sin2_2theta23, partner_spec["branch_label"])
    target_record = {
        "ordering": int(target_spec["ordering"]),
        "ordering_label": "NO" if target_spec["ordering"] == 1 else "IO",
        "branch_label": target_spec["branch_label"],
        "theta23_radians": theta23_target,
        "sin_theta23": float(np.sin(theta23_target)),
        "q": float(target_spec["q"]),
        "delta_radians": canonical_delta(float(target_spec["delta_radians"])),
        "delta_expr": target_spec["delta_expr"],
    }
    partner_record = {
        "ordering": int(partner_spec["ordering"]),
        "ordering_label": "NO" if partner_spec["ordering"] == 1 else "IO",
        "branch_label": partner_spec["branch_label"],
        "theta23_radians": theta23_partner,
        "sin_theta23": float(np.sin(theta23_partner)),
    }
    target_approx = analytic_pair(
        L_km,
        E_GeV,
        eta,
        target_record["q"],
        target_record["delta_radians"],
        target_record["ordering"],
        theta23_target,
    )
    target_exact = exact_pair(
        L_km,
        E_GeV,
        eta,
        target_record["q"],
        target_record["delta_radians"],
        target_record["ordering"],
        theta23_target,
    )
    analytic_branch = analytic_branch_roots(
        target_approx,
        L_km,
        E_GeV,
        eta,
        partner_record["ordering"],
        theta23_partner,
        q_lo=q_lo,
        q_hi=q_hi,
    )
    same_branch = bool(
        partner_record["ordering"] == target_record["ordering"]
        and abs(theta23_partner - theta23_target) < 1e-12
    )
    analytic_pool = []
    excluded_self = []
    for candidate in analytic_branch["solutions"]:
        distance_to_target = abs(candidate["q"] - target_record["q"]) + angular_distance(
            candidate["delta_radians"], target_record["delta_radians"]
        )
        entry = {
            "q": float(candidate["q"]),
            "delta_radians": float(candidate["delta_radians"]),
            "delta_over_pi": float(candidate["delta_radians"] / np.pi),
            "residual_analytic": float(candidate["residual"]),
            "distance_to_target": float(distance_to_target),
        }
        if same_branch and distance_to_target < 1e-8:
            excluded_self.append(entry)
        else:
            analytic_pool.append(entry)
    selected_analytic = None
    if analytic_pool:
        selected_analytic = min(analytic_pool, key=lambda item: _partner_distance(item, published))
    exact_pool = []
    for candidate in analytic_pool:
        refined = refine_exact_root(
            candidate["q"],
            candidate["delta_radians"],
            target_exact,
            L_km,
            E_GeV,
            eta,
            partner_record["ordering"],
            theta23_partner,
            q_lo=q_lo,
            q_hi=q_hi,
        )
        if refined["success"]:
            refined["seed_source"] = "analytic_branch_inversion"
            exact_pool.append(refined)
    exact_pool, exact_merged = deduplicate_branch_solutions(exact_pool, tol_q=1e-6, tol_delta=1e-6)
    selected_exact = None
    if selected_analytic is not None and exact_pool:
        selected_exact = min(
            exact_pool,
            key=lambda item: abs(item["q"] - selected_analytic["q"])
            + angular_distance(item["delta_radians"], selected_analytic["delta_radians"]),
        )
    exact_at_analytic_residual = None
    if selected_analytic is not None:
        exact_at_analytic = exact_pair(
            L_km,
            E_GeV,
            eta,
            selected_analytic["q"],
            selected_analytic["delta_radians"],
            partner_record["ordering"],
            theta23_partner,
        )
        exact_at_analytic_residual = float(
            max(abs(exact_at_analytic[0] - target_exact[0]), abs(exact_at_analytic[1] - target_exact[1]))
        )
    published_record = None
    if published is not None:
        published_record = {
            "q": float(published["q"]) if published.get("q") is not None else None,
            "delta_radians": None
            if published.get("delta_radians") is None
            else float(canonical_delta(published["delta_radians"])),
            "delta_expr": published.get("delta_expr"),
            "source": published.get("source"),
        }
        if published_record["delta_radians"] is not None:
            published_record["delta_over_pi"] = float(published_record["delta_radians"] / np.pi)
            pub_approx = analytic_pair(
                L_km,
                E_GeV,
                eta,
                published_record["q"],
                published_record["delta_radians"],
                partner_record["ordering"],
                theta23_partner,
            )
            pub_exact = exact_pair(
                L_km,
                E_GeV,
                eta,
                published_record["q"],
                published_record["delta_radians"],
                partner_record["ordering"],
                theta23_partner,
            )
            published_record["residual_analytic_vs_target_analytic"] = float(
                max(abs(pub_approx[0] - target_approx[0]), abs(pub_approx[1] - target_approx[1]))
            )
            published_record["residual_exact_vs_target_exact"] = float(
                max(abs(pub_exact[0] - target_exact[0]), abs(pub_exact[1] - target_exact[1]))
            )
            if published_record["residual_analytic_vs_target_analytic"] <= 1e-4:
                published_record["printed_pair_status"] = "consistent_with_rounded_labels"
            else:
                published_record["printed_pair_status"] = "printed_pair_inconsistent_with_formula"
        else:
            published_record["residual_analytic_vs_target_analytic"] = None
            published_record["residual_exact_vs_target_exact"] = None
            published_record["printed_pair_status"] = "printed_delta_not_given"
    if selected_analytic is not None:
        selected_analytic["shift_from_published_q"] = (
            None if published is None or published.get("q") is None else float(selected_analytic["q"] - published["q"])
        )
        if published is not None and published.get("delta_radians") is not None:
            selected_analytic["shift_from_published_delta_radians"] = float(
                angular_distance(selected_analytic["delta_radians"], published["delta_radians"])
            )
            selected_analytic["shift_from_published_delta_signed"] = float(
                canonical_delta(selected_analytic["delta_radians"] - published["delta_radians"])
            )
        else:
            selected_analytic["shift_from_published_delta_radians"] = None
            selected_analytic["shift_from_published_delta_signed"] = None
    if selected_exact is not None:
        selected_exact_clean = {
            "q": float(selected_exact["q"]),
            "delta_radians": float(selected_exact["delta_radians"]),
            "delta_over_pi": float(selected_exact["delta_radians"] / np.pi),
            "theta13_radians": float(selected_exact["theta13_radians"]),
            "residual": float(selected_exact["residual"]),
            "residual_nu": float(selected_exact["residual_nu"]),
            "residual_anti": float(selected_exact["residual_anti"]),
            "method": selected_exact["method"],
            "seed_source": selected_exact["seed_source"],
            "nfev": int(selected_exact["nfev"]),
            "shift_from_analytic_q": float(selected_exact["q"] - selected_analytic["q"]),
            "shift_from_analytic_delta_radians": float(
                angular_distance(selected_exact["delta_radians"], selected_analytic["delta_radians"])
            ),
        }
        if published is not None and published.get("q") is not None:
            selected_exact_clean["shift_from_published_q"] = float(selected_exact["q"] - published["q"])
        else:
            selected_exact_clean["shift_from_published_q"] = None
        if published is not None and published.get("delta_radians") is not None:
            selected_exact_clean["shift_from_published_delta_radians"] = float(
                angular_distance(selected_exact["delta_radians"], published["delta_radians"])
            )
        else:
            selected_exact_clean["shift_from_published_delta_radians"] = None
    else:
        selected_exact_clean = None
    sin_delta_target = float(np.sin(target_record["delta_radians"]))
    cp_summary = {
        "target_sin_delta": sin_delta_target,
        "analytic_partner_sin_delta": None if selected_analytic is None else float(np.sin(selected_analytic["delta_radians"])),
        "exact_partner_sin_delta": None
        if selected_exact_clean is None
        else float(np.sin(selected_exact_clean["delta_radians"])),
        "target_cp_conserving": bool(abs(sin_delta_target) < 1e-7),
        "analytic_partner_cp_conserving": None
        if selected_analytic is None
        else bool(abs(np.sin(selected_analytic["delta_radians"])) < 1e-7),
    }
    cp_summary["mixes_cp_conserving_and_violating"] = bool(
        cp_summary["target_cp_conserving"] != cp_summary["analytic_partner_cp_conserving"]
    ) if cp_summary["analytic_partner_cp_conserving"] is not None else None
    return {
        "figure": spec["figure"],
        "panel": spec["panel"],
        "mechanism": spec["mechanism"],
        "L_km": L_km,
        "E_GeV": E_GeV,
        "E_label_GeV": spec["E_label_GeV"],
        "eta": eta,
        "delta_phase_radians": spec["delta_phase_radians"],
        "sin2_2theta23": sin2_2theta23,
        "target": target_record,
        "partner_branch": partner_record,
        "target_probabilities_analytic": [float(target_approx[0]), float(target_approx[1])],
        "target_probabilities_exact": [float(target_exact[0]), float(target_exact[1])],
        "published_partner": published_record,
        "analytic_branch_status": analytic_branch["status"],
        "analytic_branch_rank": analytic_branch["matrix_rank"],
        "analytic_branch_raw_root_count": analytic_branch["raw_algebraic_root_count"],
        "analytic_branch_rejected": analytic_branch["rejected"],
        "analytic_partner_candidates": analytic_pool,
        "analytic_excluded_self": excluded_self,
        "selected_analytic_partner": selected_analytic,
        "exact_partner_candidates": [
            {
                "q": float(item["q"]),
                "delta_radians": float(item["delta_radians"]),
                "delta_over_pi": float(item["delta_radians"] / np.pi),
                "residual": float(item["residual"]),
            }
            for item in exact_pool
        ],
        "exact_merged_duplicates": exact_merged,
        "selected_exact_partner": selected_exact_clean,
        "exact_residual_at_selected_analytic": exact_at_analytic_residual,
        "cp_summary": cp_summary,
    }


def curve_rows(specs: list[dict], n_delta: int = 361) -> list[dict]:
    delta_grid = np.linspace(0.0, 2.0 * np.pi, n_delta, endpoint=False)
    rows = []
    for spec in specs:
        for series in spec["q_curves"]:
            for delta_value in delta_grid:
                p_ap, pb_ap = analytic_pair(
                    spec["L_km"],
                    spec["E_GeV"],
                    spec["eta"],
                    series["q"],
                    float(delta_value),
                    series["ordering"],
                    series["theta23_radians"],
                )
                p_ex, pb_ex = exact_pair(
                    spec["L_km"],
                    spec["E_GeV"],
                    spec["eta"],
                    series["q"],
                    float(delta_value),
                    series["ordering"],
                    series["theta23_radians"],
                )
                rows.append(
                    {
                        "figure": spec["figure"],
                        "panel": spec["panel"],
                        "mechanism": spec["mechanism"],
                        "series_label": series["series_label"],
                        "ordering_label": series["ordering_label"],
                        "ordering": series["ordering"],
                        "theta23_label": series["theta23_label"],
                        "sin_theta23": float(np.sin(series["theta23_radians"])),
                        "theta23_radians": series["theta23_radians"],
                        "L_km": spec["L_km"],
                        "E_GeV": spec["E_GeV"],
                        "E_label_GeV": spec["E_label_GeV"],
                        "eta": spec["eta"],
                        "delta_phase_radians": spec["delta_phase_radians"],
                        "q": series["q"],
                        "delta_radians": float(delta_value),
                        "P_nu_analytic": float(p_ap),
                        "P_anti_analytic": float(pb_ap),
                        "P_nu_exact": float(p_ex),
                        "P_anti_exact": float(pb_ex),
                        "abs_diff_P_nu": float(abs(p_ex - p_ap)),
                        "abs_diff_P_anti": float(abs(pb_ex - pb_ap)),
                    }
                )
    return rows
