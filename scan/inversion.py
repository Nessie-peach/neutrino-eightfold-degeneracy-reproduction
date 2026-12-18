from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, root

from physics import (
    ABS_DM31,
    DEFAULT_Q_MAX,
    DM21,
    SIN_2TH12,
    THETA12,
    analytic_bilinear_coefficients,
    analytic_pair,
    angular_distance,
    canonical_delta,
    exact_pair,
)


def _quadratic_real_roots(a: float, b: float, c: float) -> dict:
    scale = max(abs(a), abs(b), abs(c), 1.0)
    tol = 1e-14 * scale
    if abs(a) <= tol:
        linear_tol = 1e-14 * max(abs(b), abs(c), 1.0)
        if abs(b) <= linear_tol:
            return {"kind": "degenerate_quadratic", "roots": [], "discriminant": None, "double": False}
        return {"kind": "linear", "roots": [-c / b], "discriminant": 1.0, "double": False}
    disc = b * b - 4.0 * a * c
    disc_scale = max(b * b, abs(4.0 * a * c), 1e-300)
    if disc < -1e-12 * disc_scale:
        return {"kind": "complex_pair", "roots": [], "discriminant": float(disc), "double": False}
    if disc <= 0.0:
        return {"kind": "real_double", "roots": [-b / (2.0 * a)], "discriminant": 0.0, "double": True}
    sqrt_disc = float(np.sqrt(disc))
    if b == 0.0:
        qv = -0.5 * sqrt_disc
    else:
        qv = -0.5 * (b + np.copysign(sqrt_disc, b))
    if qv == 0.0:
        roots = [(-b + sqrt_disc) / (2.0 * a), (-b - sqrt_disc) / (2.0 * a)]
    else:
        first = qv / a
        second = c / qv
        roots = [first, second]
    roots.sort()
    return {"kind": "real_pair", "roots": [float(item) for item in roots], "discriminant": float(disc), "double": False}


def analytic_branch_roots(
    target_pair: tuple[float, float],
    L_km: float,
    E_GeV: float,
    eta: float,
    ordering: int,
    theta23: float,
    *,
    q_lo: float = 0.0,
    q_hi: float = DEFAULT_Q_MAX,
    theta12: float = THETA12,
    sin_2theta12: float = SIN_2TH12,
    dm21: float = DM21,
    abs_dm31: float = ABS_DM31,
    dedup_tol_q: float = 1e-9,
    dedup_tol_delta: float = 1e-9,
) -> dict:
    coefficients = analytic_bilinear_coefficients(
        L_km,
        E_GeV,
        eta,
        ordering,
        theta23,
        theta12=theta12,
        sin_2theta12=sin_2theta12,
        dm21=dm21,
        abs_dm31=abs_dm31,
    )
    matrix = coefficients["matrix"]
    constant = coefficients["constant"]
    rhs = np.array([target_pair[0] - constant, target_pair[1] - constant], dtype=float)
    U, singular_values, Vt = np.linalg.svd(matrix, full_matrices=True)
    s_max = float(singular_values[0]) if singular_values.size else 0.0
    if s_max <= 0.0:
        rank = 0
    else:
        rank = int(np.sum(singular_values > 1e-12 * s_max))
    base = {
        "target": [float(target_pair[0]), float(target_pair[1])],
        "L_km": float(L_km),
        "E_GeV": float(E_GeV),
        "eta": float(eta),
        "ordering": int(ordering),
        "theta23_radians": float(theta23),
        "q_lo": float(q_lo),
        "q_hi": float(q_hi),
        "matrix_rank": rank,
        "singular_values": [float(item) for item in singular_values],
        "f": coefficients["f"],
        "fbar": coefficients["fbar"],
        "g": coefficients["g"],
        "y": coefficients["y"],
        "delta_phase": coefficients["delta_phase"],
        "constant": constant,
        "rejected": [],
    }
    if rank < 2:
        base.update(
            {
                "status": "continuous",
                "null_dimension": int(3 - rank),
                "solutions": [],
                "raw_algebraic_root_count": 0,
                "note": "linear system rank below 2; probability map is degenerate along a continuous family at this special parameter point",
            }
        )
        return base
    particular = Vt[:2].T @ ((U.T @ rhs)[:2] / singular_values[:2])
    null_vector = Vt[2]
    null_vector = null_vector / np.linalg.norm(null_vector)
    z0, u0, v0 = (float(item) for item in particular)
    nz, nu, nv = (float(item) for item in null_vector)
    a_quad = nu * nu + nv * nv
    b_quad = 2.0 * (u0 * nu + v0 * nv) - nz
    c_quad = u0 * u0 + v0 * v0 - z0
    quad = _quadratic_real_roots(a_quad, b_quad, c_quad)
    raw_roots = quad["roots"]
    rejected = base["rejected"]
    if quad["kind"] == "complex_pair":
        rejected.append({"reason": "complex_pair_no_real_root", "discriminant": quad["discriminant"]})
    if quad["kind"] == "degenerate_quadratic":
        rejected.append({"reason": "degenerate_quadratic", "discriminant": quad["discriminant"]})
    sin2_theta23 = float(np.sin(theta23) ** 2)
    solutions = []
    for t_value in raw_roots:
        z = z0 + t_value * nz
        u = u0 + t_value * nu
        v = v0 + t_value * nv
        if not (np.isfinite(z) and np.isfinite(u) and np.isfinite(v)):
            rejected.append({"reason": "non_finite", "t": float(t_value)})
            continue
        cone_residual = abs(u * u + v * v - z)
        if cone_residual > 1e-7 * max(1.0, abs(z)):
            rejected.append({"reason": "cone_residual", "t": float(t_value), "cone_residual": float(cone_residual)})
            continue
        if z <= 0.0:
            rejected.append({"reason": "z_nonpositive", "t": float(t_value), "z": float(z)})
            continue
        x = float(np.sqrt(z))
        cos_delta = u / x
        sin_delta = v / x
        norm = float(np.hypot(cos_delta, sin_delta))
        if abs(norm - 1.0) > 1e-6:
            rejected.append({"reason": "phase_norm", "t": float(t_value), "norm": norm})
            continue
        delta = canonical_delta(float(np.arctan2(sin_delta / norm, cos_delta / norm)))
        q = float(z / sin2_theta23)
        if not (np.isfinite(q) and q_lo < q < q_hi):
            rejected.append({"reason": "q_out_of_domain", "t": float(t_value), "q": q, "delta_radians": delta})
            continue
        recomputed = analytic_pair(
            L_km,
            E_GeV,
            eta,
            q,
            delta,
            ordering,
            theta23,
            theta12=theta12,
            sin_2theta12=sin_2theta12,
            dm21=dm21,
            abs_dm31=abs_dm31,
        )
        residual = float(max(abs(recomputed[0] - target_pair[0]), abs(recomputed[1] - target_pair[1])))
        if residual > 1e-7:
            raise RuntimeError(f"analytic branch construction residual too large: {residual}")
        solutions.append(
            {
                "q": q,
                "delta_radians": delta,
                "theta13_radians": float(0.5 * np.arcsin(np.sqrt(q))),
                "x": x,
                "z": float(z),
                "u": float(u),
                "v": float(v),
                "residual": residual,
                "root_kind": quad["kind"],
                "t": float(t_value),
            }
        )
    deduped = []
    for candidate in sorted(solutions, key=lambda item: (item["q"], item["delta_radians"], item["residual"])):
        duplicate = False
        for kept in deduped:
            if abs(candidate["q"] - kept["q"]) <= dedup_tol_q and angular_distance(
                candidate["delta_radians"], kept["delta_radians"]
            ) <= dedup_tol_delta:
                duplicate = True
                break
        if not duplicate:
            deduped.append(candidate)
    deduped.sort(key=lambda item: (item["q"], item["delta_radians"]))
    base.update(
        {
            "status": "discrete",
            "null_dimension": 1,
            "raw_algebraic_root_count": len(raw_roots),
            "solutions": deduped,
            "rejected": rejected,
        }
    )
    return base


def refine_exact_root(
    seed_q: float,
    seed_delta: float,
    target_exact: tuple[float, float],
    L_km: float,
    E_GeV: float,
    eta: float,
    ordering: int,
    theta23: float,
    *,
    q_lo: float = 0.0,
    q_hi: float = DEFAULT_Q_MAX,
    theta12: float = THETA12,
    dm21: float = DM21,
    abs_dm31: float = ABS_DM31,
    residual_target: float = 1e-12,
) -> dict:
    if not q_lo < seed_q < q_hi:
        raise ValueError(f"seed q={seed_q} outside branch domain ({q_lo},{q_hi})")
    seed_delta_reduced = float(seed_delta)
    target = np.array(target_exact, dtype=float)

    def residual_vector(z: np.ndarray) -> np.ndarray:
        pair = exact_pair(
            L_km,
            E_GeV,
            eta,
            float(z[0]),
            float(z[1]),
            ordering,
            theta23,
            theta12=theta12,
            dm21=dm21,
            abs_dm31=abs_dm31,
        )
        return np.array([pair[0] - target[0], pair[1] - target[1]], dtype=float)

    method_used = "trf_bounded"
    lower_bound = max(q_lo, 1e-14)
    upper_bound = min(q_hi, 1.0 - 1e-14)
    if not lower_bound < seed_q < upper_bound:
        raise ValueError(f"seed q={seed_q} outside numerical bounds ({lower_bound},{upper_bound})")
    ls = least_squares(
        residual_vector,
        np.array([seed_q, seed_delta_reduced], dtype=float),
        bounds=([lower_bound, -np.inf], [upper_bound, np.inf]),
        x_scale="jac",
        ftol=1e-15,
        xtol=1e-15,
        gtol=1e-15,
        max_nfev=300,
    )
    q_candidate = float(ls.x[0])
    delta_candidate = canonical_delta(float(ls.x[1]))
    vector_candidate = residual_vector(np.array([q_candidate, delta_candidate]))
    residual_candidate = float(np.max(np.abs(vector_candidate)))
    nfev = int(ls.nfev)

    if not (q_lo < q_candidate < q_hi and residual_candidate < residual_target):
        try:
            sol = root(
                residual_vector,
                np.array([seed_q, seed_delta_reduced], dtype=float),
                method="hybr",
                tol=1e-12,
                options={"xtol": 1e-13, "eps": 1e-8, "maxfev": 200},
            )
            q_hybr = float(sol.x[0])
            delta_hybr = canonical_delta(float(sol.x[1]))
            if 0.0 < q_hybr < 1.0:
                vector_hybr = residual_vector(np.array([q_hybr, delta_hybr]))
                residual_hybr = float(np.max(np.abs(vector_hybr)))
                nfev += int(sol.nfev)
                if (
                    q_lo < q_hybr < q_hi
                    and residual_hybr < residual_candidate
                    and residual_hybr < residual_target
                ):
                    method_used = "hybr_polish"
                    q_candidate = q_hybr
                    delta_candidate = delta_hybr
                    vector_candidate = vector_hybr
                    residual_candidate = residual_hybr
        except ValueError:
            pass

    interior = bool(q_lo < q_candidate < q_hi)
    converged = bool(interior and residual_candidate < 1e-10)
    return {
        "success": converged,
        "strict_refinement": bool(converged and residual_candidate <= residual_target),
        "method": method_used,
        "seed_q": float(seed_q),
        "seed_delta_radians": float(seed_delta % (2.0 * np.pi)),
        "q": q_candidate,
        "delta_radians": delta_candidate,
        "theta13_radians": float(0.5 * np.arcsin(np.sqrt(max(q_candidate, 0.0)))),
        "residual": residual_candidate,
        "residual_nu": float(abs(vector_candidate[0])),
        "residual_anti": float(abs(vector_candidate[1])),
        "nfev": nfev,
        "interior": interior,
    }


def deduplicate_branch_solutions(
    solutions: list[dict],
    tol_q: float = 1e-6,
    tol_delta: float = 1e-6,
) -> tuple[list[dict], list[dict]]:
    kept: list[dict] = []
    merged: list[dict] = []
    for candidate in sorted(solutions, key=lambda item: item["residual"]):
        match = None
        for existing in kept:
            if abs(candidate["q"] - existing["q"]) <= tol_q and angular_distance(
                candidate["delta_radians"], existing["delta_radians"]
            ) <= tol_delta:
                match = existing
                break
        if match is None:
            kept.append(candidate)
        else:
            merged.append(
                {
                    "q": candidate["q"],
                    "delta_radians": candidate["delta_radians"],
                    "residual": candidate["residual"],
                    "merged_into_q": match["q"],
                    "merged_into_delta_radians": match["delta_radians"],
                }
            )
    kept.sort(key=lambda item: (item["q"], item["delta_radians"]))
    return kept, merged


def _grid_local_minima_seeds(
    target_exact: tuple[float, float],
    L_km: float,
    E_GeV: float,
    eta: float,
    ordering: int,
    theta23: float,
    q_lo: float,
    q_hi: float,
    n_q: int,
    n_delta: int,
    top_k: int,
    theta12: float,
    dm21: float,
    abs_dm31: float,
) -> list[tuple[float, float, str]]:
    q_min_grid = max(q_lo, 1e-6)
    q_grid = np.logspace(np.log10(q_min_grid), np.log10(q_hi * (1.0 - 1e-6)), n_q)
    delta_grid = np.linspace(0.0, 2.0 * np.pi, n_delta, endpoint=False)
    target = np.array(target_exact, dtype=float)
    residual_grid = np.empty((n_q, n_delta), dtype=float)
    for i, q_value in enumerate(q_grid):
        for j, delta_value in enumerate(delta_grid):
            pair = exact_pair(
                L_km,
                E_GeV,
                eta,
                float(q_value),
                float(delta_value),
                ordering,
                theta23,
                theta12=theta12,
                dm21=dm21,
                abs_dm31=abs_dm31,
            )
            residual_grid[i, j] = max(abs(pair[0] - target[0]), abs(pair[1] - target[1]))
    seeds: list[tuple[float, float, str]] = []
    local_min_indices: list[tuple[int, int]] = []
    for i in range(n_q):
        for j in range(n_delta):
            value = residual_grid[i, j]
            is_minimum = True
            for di in (-1, 0, 1):
                ii = i + di
                if ii < 0 or ii >= n_q:
                    continue
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    jj = (j + dj) % n_delta
                    if residual_grid[ii, jj] < value:
                        is_minimum = False
                        break
                if not is_minimum:
                    break
            if is_minimum:
                local_min_indices.append((i, j))
    for i, j in local_min_indices:
        seeds.append((float(q_grid[i]), float(delta_grid[j]), "grid_local_minimum"))
    flat_order = np.argsort(residual_grid.ravel())[:top_k]
    existing = {(round(i, 12), round(j, 12)) for i, j in local_min_indices}
    for flat_index in flat_order:
        i, j = np.unravel_index(int(flat_index), residual_grid.shape)
        if (i, j) in existing:
            continue
        existing.add((i, j))
        seeds.append((float(q_grid[i]), float(delta_grid[j]), "grid_low_residual"))
    return seeds


def find_exact_roots_for_branch(
    target_exact: tuple[float, float],
    L_km: float,
    E_GeV: float,
    eta: float,
    ordering: int,
    theta23: float,
    octant_label: str,
    *,
    q_lo: float = 0.0,
    q_hi: float = DEFAULT_Q_MAX,
    theta12: float = THETA12,
    sin_2theta12: float = SIN_2TH12,
    dm21: float = DM21,
    abs_dm31: float = ABS_DM31,
    use_analytic_seeds: bool = True,
    use_multistart: bool = False,
    multistart_n_q: int = 32,
    multistart_n_delta: int = 48,
    multistart_top_k: int = 16,
    dedup_tol_q: float = 1e-6,
    dedup_tol_delta: float = 1e-6,
    residual_target: float = 1e-12,
) -> dict:
    analytic_info = None
    seeds: list[tuple[float, float, str]] = []
    if use_analytic_seeds:
        analytic_info = analytic_branch_roots(
            target_exact,
            L_km,
            E_GeV,
            eta,
            ordering,
            theta23,
            q_lo=q_lo,
            q_hi=q_hi,
            theta12=theta12,
            sin_2theta12=sin_2theta12,
            dm21=dm21,
            abs_dm31=abs_dm31,
        )
        for item in analytic_info["solutions"]:
            seeds.append((float(item["q"]), float(item["delta_radians"]), "analytic_branch_inversion"))
    if analytic_info is not None and analytic_info["status"] == "continuous" and not use_multistart:
        return {
            "ordering": int(ordering),
            "ordering_label": "NO" if ordering == 1 else "IO",
            "octant": octant_label,
            "theta23_radians": float(theta23),
            "status": "continuous",
            "solutions": [],
            "failed_seeds": [],
            "merged_duplicates": [],
            "analytic_info": analytic_info,
            "multistart_used": False,
        }
    multistart_grid_summary = None
    if use_multistart:
        grid_seeds = _grid_local_minima_seeds(
            target_exact,
            L_km,
            E_GeV,
            eta,
            ordering,
            theta23,
            q_lo,
            q_hi,
            multistart_n_q,
            multistart_n_delta,
            multistart_top_k,
            theta12,
            dm21,
            abs_dm31,
        )
        multistart_grid_summary = {
            "n_q": multistart_n_q,
            "n_delta": multistart_n_delta,
            "seed_count": len(grid_seeds),
        }
        seeds.extend(grid_seeds)
    refined = []
    failed = []
    for q_seed, delta_seed, source in seeds:
        result = refine_exact_root(
            q_seed,
            delta_seed,
            target_exact,
            L_km,
            E_GeV,
            eta,
            ordering,
            theta23,
            q_lo=q_lo,
            q_hi=q_hi,
            theta12=theta12,
            dm21=dm21,
            abs_dm31=abs_dm31,
            residual_target=residual_target,
        )
        result["seed_source"] = source
        if result["success"]:
            refined.append(result)
        else:
            failed.append(
                {
                    "seed_q": q_seed,
                    "seed_delta_radians": float(delta_seed % (2.0 * np.pi)),
                    "seed_source": source,
                    "q": result["q"],
                    "delta_radians": result["delta_radians"],
                    "residual": result["residual"],
                    "interior": result["interior"],
                }
            )
    unique, merged = deduplicate_branch_solutions(refined, tol_q=dedup_tol_q, tol_delta=dedup_tol_delta)
    return {
        "ordering": int(ordering),
        "ordering_label": "NO" if ordering == 1 else "IO",
        "octant": octant_label,
        "theta23_radians": float(theta23),
        "status": "discrete",
        "solutions": unique,
        "failed_seeds": failed,
        "merged_duplicates": merged,
        "analytic_info": analytic_info,
        "multistart_used": bool(use_multistart),
        "multistart_grid_summary": multistart_grid_summary,
        "seed_counts": {
            "analytic": sum(1 for _, _, source in seeds if source == "analytic_branch_inversion"),
            "grid": sum(1 for _, _, source in seeds if source.startswith("grid_")),
        },
    }


def min_pairwise_separation(solutions: list[dict]) -> dict:
    if len(solutions) < 2:
        return {"min_q_difference": None, "min_angular_delta_difference": None, "min_combined_distance": None, "pair": None}
    best = None
    best_pair = None
    for i in range(len(solutions)):
        for j in range(i + 1, len(solutions)):
            q_diff = abs(solutions[i]["q"] - solutions[j]["q"])
            delta_diff = angular_distance(solutions[i]["delta_radians"], solutions[j]["delta_radians"])
            combined = q_diff + delta_diff
            if best is None or combined < best:
                best = combined
                best_pair = (i, j)
    return {
        "min_q_difference": float(abs(solutions[best_pair[0]]["q"] - solutions[best_pair[1]]["q"])),
        "min_angular_delta_difference": float(
            angular_distance(solutions[best_pair[0]]["delta_radians"], solutions[best_pair[1]]["delta_radians"])
        ),
        "min_combined_distance": float(best),
        "pair": [int(best_pair[0]), int(best_pair[1])],
    }
