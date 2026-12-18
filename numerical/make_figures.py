import csv
import html
import json
from pathlib import Path

import numpy as np

import bmv_core as core

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DELTA_GRID = np.linspace(0.0, 2.0 * np.pi, 361)
THETA12 = core.theta12_from_sin2_2theta12(core.SIN2_2THETA12)
THETA23_MAX = 0.25 * np.pi
COLORS = ("#1f5fa8", "#c84b31")

PHASE_LABELS = {
    "π/4": 0.25 * np.pi,
    "π/2": 0.5 * np.pi,
    "3π/4": 0.75 * np.pi,
    "π": np.pi,
}


def phase_label(value):
    for label, angle in PHASE_LABELS.items():
        if np.isclose(value, angle, rtol=0.0, atol=1.0e-12):
            return label
    return f"{value:.6f}"


def pmns_batch(theta12, theta13, theta23, deltas):
    s12, s13, s23 = np.sin([theta12, theta13, theta23])
    c12, c13, c23 = np.cos([theta12, theta13, theta23])
    eid = np.exp(1j * deltas)
    emid = np.exp(-1j * deltas)
    n = deltas.shape[0]
    U = np.empty((n, 3, 3), dtype=complex)
    U[:, 0, 0] = c13 * c12
    U[:, 0, 1] = c13 * s12
    U[:, 0, 2] = s13 * emid
    U[:, 1, 0] = -c23 * s12 - s13 * s23 * c12 * eid
    U[:, 1, 1] = c23 * c12 - s13 * s23 * s12 * eid
    U[:, 1, 2] = c13 * s23
    U[:, 2, 0] = s23 * s12 - s13 * c23 * c12 * eid
    U[:, 2, 1] = -s23 * c12 - s13 * c23 * s12 * eid
    U[:, 2, 2] = c13 * c23
    return U


def exact_curve(L_km, E_GeV, theta23, q13, ordering, eta, deltas):
    theta13 = float(core.theta13_from_sin2_2theta13(q13))
    U = pmns_batch(THETA12, theta13, theta23, deltas)
    mass = np.diag([0.0, core.DM21_EV2, ordering * core.DM31_ABS_EV2])
    result = {}
    for anti in (False, True):
        V = U.conj() if anti else U
        M0 = V @ mass @ np.swapaxes(V.conj(), -1, -2)
        H = M0.copy()
        H[:, 0, 0] += (
            core.MATTER_COEFF * eta * E_GeV * (-1.0 if anti else 1.0)
        )
        vals, W = np.linalg.eigh(H)
        phases = np.exp(-1j * 2.0 * core.PHASE_COEFF * (L_km / E_GeV) * vals)
        S = (W * phases[:, None, :]) @ np.swapaxes(W.conj(), -1, -2)
        probs = np.abs(S) ** 2
        result[anti] = probs[:, 0, 1]
    return result[False], result[True]


def point_probabilities(L_km, E_GeV, eta, series, delta):
    theta23 = series["theta23"]
    q13 = series["q13"]
    ordering = series["ordering"]
    theta13 = float(core.theta13_from_sin2_2theta13(q13))
    p_nu, _ = core.exact_probability_matrix(
        L_km, E_GeV, THETA12, theta13, theta23, delta, ordering, eta, anti=False
    )
    p_nb, _ = core.exact_probability_matrix(
        L_km, E_GeV, THETA12, theta13, theta23, delta, ordering, eta, anti=True
    )
    approx = core.analytic_mue_probs(
        L_km, E_GeV, q13, delta, theta23, ordering, eta
    )
    return {
        "P_nu_exact": float(p_nu[0, 1]),
        "P_nubar_exact": float(p_nb[0, 1]),
        "P_nu_analytic": float(approx["P_mue_nu"]),
        "P_nubar_analytic": float(approx["P_mue_nubar"]),
    }


def panel_specs():
    fig2_series = [
        {"label": "sin²2θ13=0.01", "q13": 0.01, "theta23": THETA23_MAX, "ordering": 1},
        {"label": "sin²2θ13=0.00298", "q13": 0.00298, "theta23": THETA23_MAX, "ordering": 1},
    ]
    fig2 = [
        {"letter": "a", "L_km": 1290.0, "phase": 0.75 * np.pi, "series": fig2_series},
        {"letter": "b", "L_km": 1290.0, "phase": 0.5 * np.pi, "series": fig2_series},
        {"letter": "c", "L_km": 1290.0, "phase": np.pi, "series": fig2_series},
    ]
    fig3 = [
        {
            "letter": "a",
            "L_km": 730.0,
            "phase": 0.25 * np.pi,
            "series": [
                {"label": "NO, sin²2θ13=0.01", "q13": 0.01, "theta23": THETA23_MAX, "ordering": 1},
                {"label": "IO, sin²2θ13=0.0138", "q13": 0.0138, "theta23": THETA23_MAX, "ordering": -1},
            ],
        },
        {
            "letter": "b",
            "L_km": 730.0,
            "phase": 0.5 * np.pi,
            "series": [
                {"label": "NO, sin²2θ13=0.01", "q13": 0.01, "theta23": THETA23_MAX, "ordering": 1},
                {"label": "IO, sin²2θ13=0.0106", "q13": 0.0106, "theta23": THETA23_MAX, "ordering": -1},
            ],
        },
        {
            "letter": "c",
            "L_km": 730.0,
            "phase": np.pi,
            "series": [
                {"label": "NO, sin²2θ13=0.01", "q13": 0.01, "theta23": THETA23_MAX, "ordering": 1},
                {"label": "IO, sin²2θ13=0.01", "q13": 0.01, "theta23": THETA23_MAX, "ordering": -1},
            ],
        },
    ]
    theta_lower = np.arcsin(0.585)
    theta_upper = np.arcsin(0.811)
    fig4 = [
        {
            "letter": "a",
            "L_km": 1290.0,
            "phase": 0.75 * np.pi,
            "series": [
                {"label": "low octant: sinθ23=0.585, q=0.01", "q13": 0.01, "theta23": theta_lower, "ordering": 1},
                {"label": "up octant: sinθ23=0.811, q=0.00107", "q13": 0.00107, "theta23": theta_upper, "ordering": 1},
            ],
        },
        {
            "letter": "b",
            "L_km": 1290.0,
            "phase": 0.5 * np.pi,
            "series": [
                {"label": "low octant: sinθ23=0.585, q=0.01", "q13": 0.01, "theta23": theta_lower, "ordering": 1},
                {"label": "up octant: sinθ23=0.811, q=0.0055", "q13": 0.0055, "theta23": theta_upper, "ordering": 1},
            ],
        },
        {
            "letter": "c",
            "L_km": 1290.0,
            "phase": np.pi,
            "series": [
                {"label": "low octant: sinθ23=0.585, q=0.01", "q13": 0.01, "theta23": theta_lower, "ordering": 1},
                {"label": "up octant: sinθ23=0.811, q=0.013", "q13": 0.013, "theta23": theta_upper, "ordering": 1},
            ],
        },
    ]
    return {
        "fig2": {
            "title": "Fig. 2 reproduction: (δ, θ13) degeneracy orbits, L = 1290 km, NO",
            "panels": fig2,
        },
        "fig3": {
            "title": "Fig. 3 reproduction: sgn(Δm²31) degeneracy orbits, L = 730 km",
            "panels": fig3,
        },
        "fig4": {
            "title": "Fig. 4 reproduction: (θ23, π/2 − θ23) octant degeneracy orbits, L = 1290 km",
            "panels": fig4,
        },
    }


def compute_dataset(specs):
    panels = []
    for figure_key, figure in specs.items():
        for panel in figure["panels"]:
            L_km = panel["L_km"]
            phase = panel["phase"]
            energy = core.PHASE_COEFF * core.DM31_ABS_EV2 * L_km / phase
            eta = float(core.eta_from_table_iv(L_km))
            series_out = []
            for idx, series in enumerate(panel["series"]):
                p_nu_exact, p_nb_exact = exact_curve(
                    L_km, energy, series["theta23"], series["q13"],
                    series["ordering"], eta, DELTA_GRID,
                )
                approx = core.analytic_mue_probs(
                    L_km, energy, series["q13"], DELTA_GRID,
                    series["theta23"], series["ordering"], eta,
                )
                diff_nu = np.abs(p_nu_exact - approx["P_mue_nu"])
                diff_nb = np.abs(p_nb_exact - approx["P_mue_nubar"])
                series_out.append(
                    {
                        **series,
                        "color": COLORS[idx % len(COLORS)],
                        "P_nu_exact": p_nu_exact,
                        "P_nubar_exact": p_nb_exact,
                        "P_nu_analytic": np.asarray(approx["P_mue_nu"]),
                        "P_nubar_analytic": np.asarray(approx["P_mue_nubar"]),
                        "max_abs_diff_nu": float(np.max(diff_nu)),
                        "max_abs_diff_nubar": float(np.max(diff_nb)),
                    }
                )
            panels.append(
                {
                    "figure": figure_key,
                    "letter": panel["letter"],
                    "L_km": L_km,
                    "phase_rad": phase,
                    "phase_label": phase_label(phase),
                    "energy_GeV": float(energy),
                    "eta": eta,
                    "series": series_out,
                }
            )
    return panels


def nice_limits(values):
    low = float(np.min(values))
    high = float(np.max(values))
    span = high - low
    if span <= 0.0:
        span = max(abs(high), 1.0) * 0.1
    pad = 0.06 * span
    low_p = low - pad
    high_p = high + pad
    if low >= 0.0 and low_p < 0.0:
        low_p = 0.0
    return low_p, high_p


def tick_text(value):
    if abs(value) < 1.0e-14:
        return "0"
    return f"{value:.3g}"


def fmt_value(value):
    return f"{value:.8g}"


def panel_svg(panel, x_offset, plot_top, panel_w, plot_h):
    plot_left_offset = 84
    plot_right_offset = 18
    plot_x = x_offset + plot_left_offset
    plot_y = plot_top
    plot_w = panel_w - plot_left_offset - plot_right_offset
    all_x = np.concatenate(
        [np.concatenate([s["P_nu_exact"], s["P_nu_analytic"]]) for s in panel["series"]]
    )
    all_y = np.concatenate(
        [np.concatenate([s["P_nubar_exact"], s["P_nubar_analytic"]]) for s in panel["series"]]
    )
    x_min, x_max = nice_limits(all_x)
    y_min, y_max = nice_limits(all_y)

    def map_x(value):
        return plot_x + (value - x_min) / (x_max - x_min) * plot_w

    def map_y(value):
        return plot_y + plot_h - (value - y_min) / (y_max - y_min) * plot_h

    title = (
        f"({panel['letter']}) L={panel['L_km']:.0f} km, "
        f"Δ={panel['phase_label']}, Eν={panel['energy_GeV']:.3f} GeV"
    )
    pieces = [
        f'<text x="{x_offset + 8:.1f}" y="{plot_top - 54:.1f}" '
        f'font-size="15" font-weight="bold" fill="#111">{html.escape(title)}</text>'
    ]
    for idx, series in enumerate(panel["series"]):
        ly = plot_top - 36 + 15 * idx
        pieces.append(
            f'<line x1="{x_offset + 10:.1f}" y1="{ly - 4:.1f}" '
            f'x2="{x_offset + 32:.1f}" y2="{ly - 4:.1f}" '
            f'stroke="{series["color"]}" stroke-width="2.4"/>'
        )
        pieces.append(
            f'<text x="{x_offset + 38:.1f}" y="{ly:.1f}" font-size="11.5" '
            f'fill="#222">{html.escape(series["label"])}</text>'
        )
    pieces.append(
        f'<rect x="{plot_x:.1f}" y="{plot_y:.1f}" width="{plot_w:.1f}" '
        f'height="{plot_h:.1f}" fill="#ffffff" stroke="#333" stroke-width="1"/>'
    )
    for k in range(5):
        frac = k / 4.0
        gx = plot_x + frac * plot_w
        gy = plot_y + plot_h - frac * plot_h
        value_x = x_min + frac * (x_max - x_min)
        value_y = y_min + frac * (y_max - y_min)
        pieces.append(
            f'<line x1="{gx:.1f}" y1="{plot_y:.1f}" x2="{gx:.1f}" '
            f'y2="{plot_y + plot_h:.1f}" stroke="#e8e8e8" stroke-width="0.8"/>'
        )
        pieces.append(
            f'<line x1="{plot_x:.1f}" y1="{gy:.1f}" x2="{plot_x + plot_w:.1f}" '
            f'y2="{gy:.1f}" stroke="#e8e8e8" stroke-width="0.8"/>'
        )
        pieces.append(
            f'<line x1="{gx:.1f}" y1="{plot_y + plot_h:.1f}" x2="{gx:.1f}" '
            f'y2="{plot_y + plot_h + 4:.1f}" stroke="#333" stroke-width="0.8"/>'
        )
        pieces.append(
            f'<line x1="{plot_x - 4:.1f}" y1="{gy:.1f}" x2="{plot_x:.1f}" '
            f'y2="{gy:.1f}" stroke="#333" stroke-width="0.8"/>'
        )
        pieces.append(
            f'<text x="{gx:.1f}" y="{plot_y + plot_h + 17:.1f}" font-size="10.5" '
            f'text-anchor="middle" fill="#222">{tick_text(value_x)}</text>'
        )
        pieces.append(
            f'<text x="{plot_x - 8:.1f}" y="{gy + 3.5:.1f}" font-size="10.5" '
            f'text-anchor="end" fill="#222">{tick_text(value_y)}</text>'
        )
    for series in panel["series"]:
        points_exact = " ".join(
            f"{map_x(x):.2f},{map_y(y):.2f}"
            for x, y in zip(series["P_nu_exact"], series["P_nubar_exact"])
        )
        points_analytic = " ".join(
            f"{map_x(x):.2f},{map_y(y):.2f}"
            for x, y in zip(series["P_nu_analytic"], series["P_nubar_analytic"])
        )
        pieces.append(
            f'<polyline points="{points_exact}" fill="none" '
            f'stroke="{series["color"]}" stroke-width="2"/>'
        )
        pieces.append(
            f'<polyline points="{points_analytic}" fill="none" '
            f'stroke="{series["color"]}" stroke-width="1.3" '
            f'stroke-dasharray="5 4"/>'
        )
    x_center = plot_x + 0.5 * plot_w
    pieces.append(
        f'<text x="{x_center:.1f}" y="{plot_y + plot_h + 36:.1f}" '
        f'font-size="12" text-anchor="middle" fill="#111">P(νμ→νe)</text>'
    )
    y_center = plot_y + 0.5 * plot_h
    pieces.append(
        f'<text transform="translate({x_offset + 18:.1f},{y_center:.1f}) rotate(-90)" '
        f'font-size="12" text-anchor="middle" fill="#111">'
        f'P(ν̄μ→ν̄e)</text>'
    )
    return pieces


def make_figure_svg(figure_key, figure, panels):
    panel_w = 430
    plot_h = 230
    margin_left = 26
    margin_right = 22
    margin_top = 76
    gap = 30
    height = margin_top + 54 + plot_h + 52
    width = margin_left + margin_right + 3 * panel_w + 2 * gap
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="24" font-size="19" font-weight="bold" '
        f'text-anchor="middle" fill="#111">{html.escape(figure["title"])}</text>',
        f'<text x="{width / 2:.1f}" y="43" font-size="11.5" text-anchor="middle" '
        f'fill="#444">solid: exact 3×3 diagonalization; dashed: BMV Eqs.(9)–(16); '
        f'phase-priority energies; Table IV η(L); sin²2θ12=0.8; '
        f'Δm²21=5e-5 eV², |Δm²31|=3e-3 eV²</text>',
    ]
    plot_top = margin_top + 54
    for idx, panel in enumerate(panels):
        x_offset = margin_left + idx * (panel_w + gap)
        parts.extend(panel_svg(panel, x_offset, plot_top, panel_w, plot_h))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def closest_partner_check(panel, target_index, target_delta, partner_index):
    dense = np.linspace(0.0, 2.0 * np.pi, 20001)
    target = point_probabilities(
        panel["L_km"], panel["energy_GeV"], panel["eta"],
        panel["series"][target_index], target_delta,
    )
    partner = panel["series"][partner_index]
    p_nu_ex, p_nb_ex = exact_curve(
        panel["L_km"], panel["energy_GeV"], partner["theta23"],
        partner["q13"], partner["ordering"], panel["eta"], dense,
    )
    approx = core.analytic_mue_probs(
        panel["L_km"], panel["energy_GeV"], partner["q13"], dense,
        partner["theta23"], partner["ordering"], panel["eta"],
    )
    dist_ex = np.maximum(
        np.abs(p_nu_ex - target["P_nu_exact"]),
        np.abs(p_nb_ex - target["P_nubar_exact"]),
    )
    dist_an = np.maximum(
        np.abs(np.asarray(approx["P_mue_nu"]) - target["P_nu_analytic"]),
        np.abs(np.asarray(approx["P_mue_nubar"]) - target["P_nubar_analytic"]),
    )
    i_ex = int(np.argmin(dist_ex))
    i_an = int(np.argmin(dist_an))
    return {
        "closest_partner_delta_exact_rad": float(dense[i_ex]),
        "closest_partner_delta_analytic_rad": float(dense[i_an]),
        "exact_nearest_residual": float(dist_ex[i_ex]),
        "analytic_nearest_residual": float(dist_an[i_an]),
        "search_delta_points": int(dense.size),
    }


def published_pair_checks(panels_by_key):
    status_consistent = "consistent_with_rounded_labels"
    status_inconsistent = "printed_pair_inconsistent_with_formula"
    status_no_delta = "printed_delta_not_given"
    specs = [
        {
            "figure": "fig2", "panel": "a",
            "target_series_index": 0, "target_delta_rad": 0.0,
            "partner_series_index": 1, "partner_delta_rad": 1.48 * np.pi,
            "partner_delta_expr": "1.48 pi",
            "printed_pair_status": status_consistent,
            "source": "Sec. II.C text: (0.01, 0) matched to (0.00298, 1.48 pi)",
        },
        {
            "figure": "fig2", "panel": "b",
            "target_series_index": 0, "target_delta_rad": 0.0,
            "partner_series_index": 0, "partner_delta_rad": np.pi,
            "partner_delta_expr": "pi",
            "printed_pair_status": status_consistent,
            "source": "Case (ii): delta <-> pi - delta at Delta = pi/2",
        },
        {
            "figure": "fig2", "panel": "c",
            "target_series_index": 0, "target_delta_rad": 0.5 * np.pi,
            "partner_series_index": 0, "partner_delta_rad": 1.5 * np.pi,
            "partner_delta_expr": "3 pi/2",
            "printed_pair_status": status_consistent,
            "source": "Case (iii): delta <-> 2 pi - delta at Delta = pi",
        },
        {
            "figure": "fig3", "panel": "a",
            "target_series_index": 0, "target_delta_rad": 0.0,
            "partner_series_index": 1, "partner_delta_rad": 4.0 * np.pi / 3.0,
            "partner_delta_expr": "4 pi/3",
            "printed_pair_status": status_inconsistent,
            "source": "Sec. II.D text: NO (0.01, 0) vs IO (0.0138, 4 pi/3)",
        },
        {
            "figure": "fig3", "panel": "b",
            "target_series_index": 0, "target_delta_rad": 0.0,
            "partner_series_index": 1, "partner_delta_rad": 0.5 * np.pi,
            "partner_delta_expr": "pi/2",
            "printed_pair_status": status_inconsistent,
            "source": "Fig.3b printed IO q=0.0106 label paired with delta=pi/2",
        },
        {
            "figure": "fig3", "panel": "c",
            "target_series_index": 0, "target_delta_rad": 0.5 * np.pi,
            "partner_series_index": 1, "partner_delta_rad": 0.5 * np.pi,
            "partner_delta_expr": "pi/2",
            "printed_pair_status": status_consistent,
            "source": "Fig.3c printed IO q=0.01 comparison near delta=pi/2",
        },
        {
            "figure": "fig4", "panel": "a",
            "target_series_index": 0, "target_delta_rad": 0.0,
            "partner_series_index": 1, "partner_delta_rad": 4.0 * np.pi / 3.0,
            "partner_delta_expr": "4 pi/3",
            "printed_pair_status": status_consistent,
            "source": (
                "Sec. II.E text: lower (0.01, sin theta23=0.585, 0) vs "
                "upper (0.00107, sin theta23=0.811, 4 pi/3)"
            ),
        },
        {
            "figure": "fig4", "panel": "b",
            "target_series_index": 0, "target_delta_rad": 0.0,
            "partner_series_index": 1, "partner_delta_rad": None,
            "partner_delta_expr": None,
            "printed_pair_status": status_no_delta,
            "source": "Fig.4b printed upper q=0.0055; partner delta not printed",
        },
        {
            "figure": "fig4", "panel": "c",
            "target_series_index": 0, "target_delta_rad": 0.5 * np.pi,
            "partner_series_index": 1, "partner_delta_rad": None,
            "partner_delta_expr": None,
            "printed_pair_status": status_no_delta,
            "source": "Fig.4c printed upper q=0.013; partner delta not printed",
        },
    ]
    checks = []
    for spec in specs:
        key = f"{spec['figure']}{spec['panel']}"
        panel = panels_by_key[key]
        target_series = panel["series"][spec["target_series_index"]]
        partner_series = panel["series"][spec["partner_series_index"]]
        a = point_probabilities(
            panel["L_km"], panel["energy_GeV"], panel["eta"],
            target_series, spec["target_delta_rad"],
        )
        entry = {
            "name": (
                f"{key}: series {spec['target_series_index']} vs "
                f"series {spec['partner_series_index']}"
            ),
            "figure": spec["figure"],
            "panel": spec["panel"],
            "source": spec["source"],
            "printed_pair_status": spec["printed_pair_status"],
            "target_series_index": spec["target_series_index"],
            "target_series_label": target_series["label"],
            "target_delta_rad": float(spec["target_delta_rad"]),
            "partner_series_index": spec["partner_series_index"],
            "partner_series_label": partner_series["label"],
            "partner_delta_expr": spec["partner_delta_expr"],
            "point_a": {"delta_rad": float(spec["target_delta_rad"]), **a},
        }
        if spec["partner_delta_rad"] is not None:
            delta_b = float(spec["partner_delta_rad"])
            b = point_probabilities(
                panel["L_km"], panel["energy_GeV"], panel["eta"],
                partner_series, delta_b,
            )
            entry.update(
                {
                    "partner_delta_rad": delta_b,
                    "point_b": {"delta_rad": delta_b, **b},
                    "exact_pair_max_abs_diff": max(
                        abs(a["P_nu_exact"] - b["P_nu_exact"]),
                        abs(a["P_nubar_exact"] - b["P_nubar_exact"]),
                    ),
                    "analytic_pair_max_abs_diff": max(
                        abs(a["P_nu_analytic"] - b["P_nu_analytic"]),
                        abs(a["P_nubar_analytic"] - b["P_nubar_analytic"]),
                    ),
                }
            )
        else:
            entry["partner_delta_rad"] = None
            entry["point_b"] = None
            entry.update(
                closest_partner_check(
                    panel, spec["target_series_index"],
                    spec["target_delta_rad"], spec["partner_series_index"],
                )
            )
        checks.append(entry)
    return checks


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    specs = panel_specs()
    panels = compute_dataset(specs)
    panels_by_key = {
        f"{panel['figure']}{panel['letter']}": panel for panel in panels
    }
    csv_path = RESULTS / "fig2_4_curves.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "figure", "panel", "series_index", "series_label", "ordering",
                "q13_sin2_2theta13", "theta23_rad", "L_km", "E_GeV",
                "delta_rad", "P_nu_exact", "P_nubar_exact",
                "P_nu_analytic", "P_nubar_analytic",
            ]
        )
        for panel in panels:
            for series_index, series in enumerate(panel["series"]):
                for i, delta in enumerate(DELTA_GRID):
                    writer.writerow(
                        [
                            panel["figure"], panel["letter"], series_index,
                            series["label"], series["ordering"], series["q13"],
                            fmt_value(series["theta23"]), fmt_value(panel["L_km"]),
                            fmt_value(panel["energy_GeV"]), fmt_value(float(delta)),
                            f"{series['P_nu_exact'][i]:.10e}",
                            f"{series['P_nubar_exact'][i]:.10e}",
                            f"{series['P_nu_analytic'][i]:.10e}",
                            f"{series['P_nubar_analytic'][i]:.10e}",
                        ]
                    )
    figure_paths = []
    for figure_key, figure in specs.items():
        svg = make_figure_svg(
            figure_key, figure,
            [panel for panel in panels if panel["figure"] == figure_key],
        )
        path = FIGURES / f"{figure_key}.svg"
        path.write_text(svg, encoding="utf-8")
        figure_paths.append(path)
    panel_summary = []
    for panel in panels:
        series_summary = []
        for series in panel["series"]:
            series_summary.append(
                {
                    "label": series["label"],
                    "q13": series["q13"],
                    "theta23_rad": float(series["theta23"]),
                    "ordering": series["ordering"],
                    "max_abs_analytic_vs_exact_nu": series["max_abs_diff_nu"],
                    "max_abs_analytic_vs_exact_nubar": series["max_abs_diff_nubar"],
                    "max_P_nu": float(np.max(series["P_nu_exact"])),
                    "max_P_nubar": float(np.max(series["P_nubar_exact"])),
                }
            )
        panel_summary.append(
            {
                "figure": panel["figure"],
                "panel": panel["letter"],
                "key": f"{panel['figure']}{panel['letter']}",
                "L_km": panel["L_km"],
                "phase_rad": panel["phase_rad"],
                "phase_label": panel["phase_label"],
                "energy_GeV": panel["energy_GeV"],
                "eta": panel["eta"],
                "series": series_summary,
                "max_abs_analytic_vs_exact": max(
                    max(s["max_abs_diff_nu"], s["max_abs_diff_nubar"])
                    for s in panel["series"]
                ),
            }
        )
    pair_checks = published_pair_checks(panels_by_key)
    explicit_checks = [
        check for check in pair_checks if check.get("analytic_pair_max_abs_diff") is not None
    ]
    consistent_explicit_checks = [
        check
        for check in explicit_checks
        if check["printed_pair_status"] == "consistent_with_rounded_labels"
    ]
    inconsistent_checks = [
        check
        for check in explicit_checks
        if check["printed_pair_status"] == "printed_pair_inconsistent_with_formula"
    ]
    summary = {
        "scope": (
            "Fig. 2-4 reproduction curves for hep-ph/0112119 with historical "
            "parameters, phase-priority energies, Table IV eta(L), independent "
            "3x3 exact diagonalization and BMV Eqs.(9)-(16)."
        ),
        "constants": {
            "phase_coeff": core.PHASE_COEFF,
            "matter_coeff": core.MATTER_COEFF,
            "dm21_eV2": core.DM21_EV2,
            "dm31_abs_eV2": core.DM31_ABS_EV2,
            "sin2_2theta12": core.SIN2_2THETA12,
        },
        "delta_grid": {
            "n_points": int(DELTA_GRID.size),
            "start_rad": 0.0,
            "stop_rad": float(2.0 * np.pi),
        },
        "energy_convention": (
            "phase-priority: E = 1.27*3e-3*L/Delta; figure labels 2.09/3.13/"
            "1.565/3.54/1.77/0.885 GeV are rounded."
        ),
        "panels": panel_summary,
        "overall_max_abs_analytic_vs_exact": max(
            panel["max_abs_analytic_vs_exact"] for panel in panel_summary
        ),
        "published_pair_checks": pair_checks,
        "max_abs_analytic_vs_exact_published_pair": max(
            check["analytic_pair_max_abs_diff"] for check in explicit_checks
        ),
        "max_abs_analytic_vs_exact_printed_pairs_consistent": max(
            check["analytic_pair_max_abs_diff"] for check in consistent_explicit_checks
        ),
        "inconsistent_printed_pair_names": [
            check["name"] for check in inconsistent_checks
        ],
        "printed_pair_status_counts": {
            "consistent_with_rounded_labels": len(consistent_explicit_checks),
            "printed_pair_inconsistent_with_formula": len(inconsistent_checks),
            "printed_delta_not_given": sum(
                1
                for check in pair_checks
                if check["printed_pair_status"] == "printed_delta_not_given"
            ),
        },
        "files": {
            "curves_csv": str(csv_path.relative_to(ROOT)),
            "figures": [str(path.relative_to(ROOT)) for path in figure_paths],
        },
    }
    json_path = RESULTS / "fig2_4_reproduction.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Fig.2-4 panels:", len(panel_summary))
    print("overall max |analytic-exact|:", summary["overall_max_abs_analytic_vs_exact"])
    print("published pair max analytic diff:", summary["max_abs_analytic_vs_exact_published_pair"])
    for check in pair_checks:
        if check.get("partner_delta_rad") is None:
            print(
                "pair:", check["name"], check["printed_pair_status"],
                "nearest_exact=", check["exact_nearest_residual"],
                "nearest_analytic=", check["analytic_nearest_residual"],
                "best_delta_exact=", check["closest_partner_delta_exact_rad"],
                "best_delta_analytic=", check["closest_partner_delta_analytic_rad"],
            )
        else:
            print(
                "pair:", check["name"], check["printed_pair_status"],
                "exact_diff=", check["exact_pair_max_abs_diff"],
                "analytic_diff=", check["analytic_pair_max_abs_diff"],
            )
    print("saved:", json_path, csv_path, [str(p) for p in figure_paths])
    return summary


if __name__ == "__main__":
    main()
