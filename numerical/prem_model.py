import hashlib
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parent / "data" / "prem_obspy_92fd028.nd"
EARTH_RADIUS_KM = 6371.0
LABELS = ("mantle", "outer-core", "inner-core")


def parse_prem_segments(path=DATA_PATH):
    rows = []
    for line in Path(path).read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped in LABELS:
            continue
        parts = stripped.split()
        if len(parts) != 6:
            raise ValueError(f"unexpected PREM row: {line!r}")
        rows.append((float(parts[0]), float(parts[3])))
    if not rows:
        raise ValueError("empty PREM table")
    if rows[-1][0] != EARTH_RADIUS_KM:
        raise ValueError("PREM table does not end at 6371 km")
    segments = []
    for i in range(len(rows) - 1):
        z0, rho0 = rows[i]
        z1, rho1 = rows[i + 1]
        if z1 > z0:
            segments.append((z0, z1, rho0, rho1))
        elif z1 < z0:
            raise ValueError("PREM depths are not monotone")
    return segments


def prem_density_depth(depth_km, segments=None):
    if segments is None:
        segments = parse_prem_segments()
    depth = np.asarray(depth_km, dtype=float)
    if np.any(depth < 0.0) or np.any(depth > EARTH_RADIUS_KM):
        raise ValueError("depth must lie in [0, 6371] km")
    out = np.full(depth.shape, np.nan)
    for i, (z0, z1, rho0, rho1) in enumerate(segments):
        if i == len(segments) - 1:
            mask = (depth >= z0) & (depth <= z1)
        else:
            mask = (depth >= z0) & (depth < z1)
        out[mask] = rho0 + (rho1 - rho0) * (depth[mask] - z0) / (z1 - z0)
    if np.any(np.isnan(out)):
        raise ValueError("depth outside PREM segments")
    return out


def chord_depth(path_fraction_or_km, L_km, R_km=EARTH_RADIUS_KM):
    s = np.asarray(path_fraction_or_km, dtype=float)
    if not (0.0 < L_km <= 2.0 * R_km):
        raise ValueError("chord length must lie in (0, 2 R]")
    r_min_sq = R_km * R_km - 0.25 * L_km * L_km
    r_min_sq = max(r_min_sq, 0.0)
    radius = np.sqrt(r_min_sq + (s - 0.5 * L_km) ** 2)
    return R_km - radius


def chord_eta_profile(s_km, L_km, ye=0.5, segments=None):
    return ye * prem_density_depth(chord_depth(s_km, L_km), segments=segments)


def chord_average_eta(L_km, ye=0.5, segments=None, gauss_order=16):
    if segments is None:
        segments = parse_prem_segments()
    r_min_sq = max(EARTH_RADIUS_KM * EARTH_RADIUS_KM - 0.25 * L_km * L_km, 0.0)
    max_depth = EARTH_RADIUS_KM - np.sqrt(r_min_sq)
    boundaries = {0.0, float(L_km)}
    depths = {seg[0] for seg in segments} | {seg[1] for seg in segments}
    for depth_value in depths:
        if 0.0 < depth_value < max_depth:
            offset_sq = (EARTH_RADIUS_KM - depth_value) ** 2 - r_min_sq
            if offset_sq > 0.0:
                offset = np.sqrt(offset_sq)
                for s_value in (0.5 * L_km - offset, 0.5 * L_km + offset):
                    if 0.0 < s_value < L_km:
                        boundaries.add(float(s_value))
    edges = np.sort(np.array(list(boundaries), dtype=float))
    nodes, weights = np.polynomial.legendre.leggauss(gauss_order)
    total_integral = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        if right <= left:
            continue
        midpoint = 0.5 * (left + right)
        half_width = 0.5 * (right - left)
        samples = midpoint + half_width * nodes
        depths = chord_depth(samples, L_km)
        densities = prem_density_depth(depths, segments=segments)
        total_integral += half_width * float(np.sum(weights * densities))
    return ye * total_integral / L_km


def chord_layer_etas(
    L_km,
    n_layers,
    ye=0.5,
    segments=None,
    gauss_order=4,
):
    if segments is None:
        segments = parse_prem_segments()
    nodes, weights = np.polynomial.legendre.leggauss(gauss_order)
    edges = np.linspace(0.0, L_km, n_layers + 1)
    s0 = edges[:-1, None]
    s1 = edges[1:, None]
    samples = 0.5 * (s0 + s1) + 0.5 * (s1 - s0) * nodes[None, :]
    depths = chord_depth(samples, L_km)
    densities = prem_density_depth(depths, segments=segments)
    layer_avg = 0.5 * np.sum(densities * weights[None, :], axis=1)
    return ye * layer_avg


def prem_sha256(path=DATA_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
