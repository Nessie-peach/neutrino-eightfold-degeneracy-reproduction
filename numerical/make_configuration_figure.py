from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT.parent / "figures"


def fmt_tick(value):
    if abs(value) < 1e-14:
        return "0"
    if abs(value - round(value)) < 1e-12:
        return str(int(round(value)))
    return f"{value:.3g}"


def curve_polyline(points, map_x, map_y, y_floor, y_ceil):
    segments = []
    current = []
    for x, y in points:
        if y is None or not np.isfinite(y) or y <= 0.0 or y < y_floor or y > y_ceil:
            if current:
                segments.append(current)
                current = []
            continue
        current.append(f"{map_x(x):.2f},{map_y(y):.2f}")
    if current:
        segments.append(current)
    return segments


def panel_a(pi2, three, x0, y0, width, height):
    left = x0 + 62
    top = y0 + 28
    plot_w = width - 90
    plot_h = height - 104
    l_min, l_max = 0.0, 4000.0
    log_min, log_max = -4.0, 0.0

    def map_x(value):
        return left + (value - l_min) / (l_max - l_min) * plot_w

    def map_y_from_log(log_value):
        return top + plot_h - (log_value - log_min) / (log_max - log_min) * plot_h

    parts = [
        f'<text x="{x0 + 8:.1f}" y="{y0 + 4:.1f}" font-size="16" font-weight="bold" fill="#111">'
        f'(a) Eq. (30) threshold curves (reproduction of Fig. 5)</text>',
        f'<text x="{x0 + 8:.1f}" y="{y0 + 20:.1f}" font-size="11" fill="#444">'
        f'Table IV η(L); δm²₃₁=3×10⁻³ eV², sin²2θ₁₂=0.8, sin²2θ₂₃=1; y scaled as in original Fig. 5</text>',
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        f'fill="#ffffff" stroke="#333" stroke-width="1"/>',
    ]
    for log_tick in (-4.0, -3.0, -2.0, -1.0, 0.0):
        y = map_y_from_log(log_tick)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.2f}" x2="{left + plot_w:.1f}" y2="{y:.2f}" '
            f'stroke="#e6e6e6" stroke-width="0.8"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.2f}" font-size="10.5" text-anchor="end" '
            f'fill="#222">1e{int(log_tick)}</text>'
        )
    for value in (0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0):
        x = map_x(value)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top:.1f}" x2="{x:.2f}" y2="{top + plot_h:.1f}" '
            f'stroke="#f0f0f0" stroke-width="0.7"/>'
        )
        if value in (0.0, 1000.0, 2000.0, 3000.0, 4000.0):
            parts.append(
                f'<text x="{x:.1f}" y="{top + plot_h + 17:.1f}" font-size="10.5" '
                f'text-anchor="middle" fill="#222">{int(value)}</text>'
            )
    for L_km in (1290.0, 2600.0):
        x = map_x(L_km)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            f'stroke="#888" stroke-width="1" stroke-dasharray="3 3"/>'
        )

    styles = {"pi2": ("#1f5fa8", "none"), "3pi2": ("#c84b31", "6 4")}
    for key, dataset in (("pi2", pi2), ("3pi2", three)):
        color, dash = styles[key]
        points = [(row["L_km"], row["q_min_scaled"]) for row in dataset
                  if 0.5 <= row["E_GeV"] <= 10.0]
        segments = curve_polyline(points, map_x, lambda v: map_y_from_log(np.log10(v)), 1e-4, 1.0)
        for segment in segments:
            if len(segment) < 2:
                continue
            dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            parts.append(
                f'<polyline points="{" ".join(segment)}" fill="none" stroke="{color}" '
                f'stroke-width="2"{dash_attr}/>'
            )

    # Energy ticks along curves, analogous to labels in original Fig. 5.
    def curve_q_at_L(dataset, L_km):
        xs = np.array([row["L_km"] for row in dataset], dtype=float)
        ys = np.array([row["q_min_scaled"] for row in dataset], dtype=float)
        if L_km < xs[0] or L_km > xs[-1]:
            return None
        return float(np.interp(L_km, xs, ys))

    energy_marks_pi2 = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    for energy in energy_marks_pi2:
        L_km = energy * (0.5 * np.pi) / (1.27 * 3.0e-3)
        q = curve_q_at_L(pi2, L_km)
        if q is None or q < 1e-4 or q > 1.0:
            continue
        x, y = map_x(L_km), map_y_from_log(np.log10(q))
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.1" fill="#1f5fa8"/>')
        parts.append(
            f'<text x="{x + 4:.1f}" y="{y - 4:.1f}" font-size="9.5" fill="#1f5fa8">'
            f'{energy:g}</text>'
        )
    energy_marks_3 = [1.5, 2.0, 2.5, 3.0]
    for energy in energy_marks_3:
        L_km = energy * (1.5 * np.pi) / (1.27 * 3.0e-3)
        q = curve_q_at_L(three, L_km)
        if q is None or q < 1e-4 or q > 1.0:
            continue
        x, y = map_x(L_km), map_y_from_log(np.log10(q))
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.1" fill="#c84b31"/>')
        parts.append(
            f'<text x="{x + 4:.1f}" y="{y + 12:.1f}" font-size="9.5" fill="#c84b31">'
            f'{energy:g}</text>'
        )

    parts.extend(
        [
            f'<line x1="{left + 12:.1f}" y1="{top + 16:.1f}" x2="{left + 38:.1f}" y2="{top + 16:.1f}" '
            f'stroke="#1f5fa8" stroke-width="2"/>',
            f'<text x="{left + 44:.1f}" y="{top + 20:.1f}" font-size="11" fill="#111">Δ = π/2</text>',
            f'<line x1="{left + 12:.1f}" y1="{top + 34:.1f}" x2="{left + 38:.1f}" y2="{top + 34:.1f}" '
            f'stroke="#c84b31" stroke-width="2" stroke-dasharray="6 4"/>',
            f'<text x="{left + 44:.1f}" y="{top + 38:.1f}" font-size="11" fill="#111">Δ = 3π/2</text>',
            f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 35:.1f}" font-size="12" '
            f'text-anchor="middle" fill="#111">L (km)</text>',
            f'<text transform="translate({left - 44:.1f},{top + plot_h / 2:.1f}) rotate(-90)" '
            f'font-size="11" text-anchor="middle" fill="#111">'
            f'(sin²2θ₁₃)(5×10⁻⁵ eV²/δm²₂₁)²</text>',
            f'<text x="{map_x(1290.0):.1f}" y="{top + plot_h - 8:.1f}" font-size="9.5" '
            f'text-anchor="middle" fill="#555">1290</text>',
            f'<text x="{map_x(2600.0):.1f}" y="{top + plot_h - 8:.1f}" font-size="9.5" '
            f'text-anchor="middle" fill="#555">2600</text>',
            f'<text x="{left + plot_w - 8:.1f}" y="{top + plot_h - 10:.1f}" font-size="9.5" '
            f'text-anchor="end" fill="#555">numbers = Eν (GeV)</text>',
        ]
    )
    return parts


def panel_b(second, x0, y0, width, height):
    left = x0 + 58
    top = y0 + 28
    plot_w = width - 86
    plot_h = height - 104
    curve = second["second_measurement_curve"]
    deltas = np.array(curve["delta_rad"], dtype=float)
    p_nu = np.array(curve["analytic_P_nu"], dtype=float)
    p_nb = np.array(curve["analytic_P_nubar"], dtype=float)
    e_nu = np.array(curve["exact_P_nu"], dtype=float)
    e_nb = np.array(curve["exact_P_nubar"], dtype=float)
    y_max = float(max(np.max(p_nu), np.max(p_nb), np.max(e_nu), np.max(e_nb)))
    if y_max <= 0.002:
        y_max = 0.002
    elif y_max <= 0.004:
        y_max = 0.004
    else:
        y_max = 0.001 * float(np.ceil(y_max * 1.12 / 0.001))

    def map_x(value):
        return left + value / (2.0 * np.pi) * plot_w

    def map_y(value):
        return top + plot_h - value / y_max * plot_h

    parts = [
        f'<text x="{x0 + 8:.1f}" y="{y0 + 4:.1f}" font-size="16" font-weight="bold" fill="#111">'
        f'(b) Scenario A second measurement at Δ₂ = π</text>',
        f'<text x="{x0 + 8:.1f}" y="{y0 + 20:.1f}" font-size="11" fill="#444">'
        f'L=1290 km, E₂=1.564 GeV, η=1.5122409, sin²2θ₁₃=0.01, NO, sin²2θ₂₃=1</text>',
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        f'fill="#ffffff" stroke="#333" stroke-width="1"/>',
    ]
    for k in range(5):
        value = y_max * k / 4.0
        y = map_y(value)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.2f}" x2="{left + plot_w:.1f}" y2="{y:.2f}" '
            f'stroke="#e6e6e6" stroke-width="0.8"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 3.5:.2f}" font-size="10.5" text-anchor="end" '
            f'fill="#222">{fmt_tick(value)}</text>'
        )
    for frac, label in ((0.0, "0"), (0.25, "π/2"), (0.5, "π"), (0.75, "3π/2"), (1.0, "2π")):
        x = left + frac * plot_w
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            f'stroke="#ededed" stroke-width="0.8"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 17:.1f}" font-size="10.5" '
            f'text-anchor="middle" fill="#222">{label}</text>'
        )
    for delta_mark in (0.25 * np.pi, 0.75 * np.pi):
        x = map_x(delta_mark)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}" y2="{top + plot_h:.1f}" '
            f'stroke="#777" stroke-width="1" stroke-dasharray="3 3"/>'
        )

    def polyline(values, color, width_px, dash=None):
        points = " ".join(
            f"{map_x(x):.2f},{map_y(y):.2f}" for x, y in zip(deltas, values)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="{width_px}"{dash_attr}/>'
        )

    parts.append(polyline(p_nu, "#1f5fa8", 2.1))
    parts.append(polyline(p_nb, "#c84b31", 2.1))
    parts.append(polyline(e_nu, "#1f5fa8", 1.1, "2 3"))
    parts.append(polyline(e_nb, "#c84b31", 1.1, "2 3"))

    # Mark the example pair delta=pi/4 and 3pi/4 on analytic P_nu.
    for delta_mark in (0.25 * np.pi, 0.75 * np.pi):
        idx = int(np.argmin(np.abs(deltas - delta_mark)))
        x, y = map_x(deltas[idx]), map_y(p_nu[idx])
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.2" fill="#1f5fa8"/>')
    parts.extend(
        [
            f'<line x1="{left + 10:.1f}" y1="{top + 14:.1f}" x2="{left + 32:.1f}" y2="{top + 14:.1f}" '
            f'stroke="#1f5fa8" stroke-width="2.1"/>',
            f'<text x="{left + 38:.1f}" y="{top + 18:.1f}" font-size="10.5" fill="#111">'
            f'analytic P(νμ→νe)</text>',
            f'<line x1="{left + 10:.1f}" y1="{top + 30:.1f}" x2="{left + 32:.1f}" y2="{top + 30:.1f}" '
            f'stroke="#c84b31" stroke-width="2.1"/>',
            f'<text x="{left + 38:.1f}" y="{top + 34:.1f}" font-size="10.5" fill="#111">'
            f'analytic P(ν̄μ→ν̄e)</text>',
            f'<text x="{left + 38:.1f}" y="{top + 49:.1f}" font-size="10" fill="#555">'
            f'dotted: exact 3×3</text>',
            f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 35:.1f}" font-size="12" '
            f'text-anchor="middle" fill="#111">δ (rad)</text>',
            f'<text transform="translate({left - 42:.1f},{top + plot_h / 2:.1f}) rotate(-90)" '
            f'font-size="11" text-anchor="middle" fill="#111">probability</text>',
            f'<text x="{map_x(0.25 * np.pi) - 4:.1f}" y="{map_y(0.35 * y_max):.1f}" '
            f'font-size="10" text-anchor="end" fill="#333">δ=π/4</text>',
            f'<text x="{map_x(0.75 * np.pi) + 4:.1f}" y="{map_y(0.35 * y_max):.1f}" '
            f'font-size="10" text-anchor="start" fill="#333">δ=3π/4</text>',
        ]
    )
    return parts


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = json.loads((RESULTS / "configuration_criteria.json").read_text(encoding="utf-8"))
    pi2 = data["fig5_curves"]["delta_pi_over_2"]
    three = data["fig5_curves"]["delta_3pi_over_2"]
    second = data["scenario_a_second_measurement"]
    width = 1160
    height = 540
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="24" font-size="19" font-weight="bold" '
        f'text-anchor="middle" fill="#111">BMV 2002 Section III configuration criteria: '
        f'Fig. 5 threshold and second measurement</text>',
        f'<text x="{width / 2:.1f}" y="43" font-size="11.5" text-anchor="middle" fill="#444">'
        f'historical constants 1.27 and 1.52×10⁻⁴; Table IV average density; '
        f'probability-level reproduction (no event-rate or χ² fit)</text>',
    ]
    parts.extend(panel_a(pi2, three, 16, 60, 560, 450))
    parts.extend(panel_b(second, 590, 60, 550, 450))
    parts.append("</svg>")
    out = FIGURES / "fig5_configuration.svg"
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("saved:", out)
    return out


if __name__ == "__main__":
    main()
