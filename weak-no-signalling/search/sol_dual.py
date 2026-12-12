#!/usr/bin/env python3
"""Explicit 118-coordinate CGLMP dual and fixed-box checks."""
import argparse
from fractions import Fraction
from itertools import combinations, product
import json
from math import sqrt
from pathlib import Path
import sys
import warnings

import cvxpy as cp
import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent.parent  # weak-no-signalling/
CERTIFICATE = HERE.parent / "certificate"
sys.dont_write_bytecode = True
sys.path.insert(0, str(CERTIFICATE))
from quadratic import Q3, R3, ZERO, matmul, transpose  # noqa: E402
from verify import CLASSES, PAIRS, dual_matrix, positive_rational  # noqa: E402
sys.path.pop(0)

T_STAR = 2 + 2 / sqrt(3)
COLUMN_COUNT = 118
N = 13
DROPPED = slice(106, 112)
SIGNS = slice(7, 79)
CLARABEL_OPTIONS = {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12,
                    "tol_feas": 1e-12, "max_iter": 300}
SCS_OPTIONS = {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iters": 100_000}
SOLVER_OPTIONS = {"CLARABEL": CLARABEL_OPTIONS, "SCS": SCS_OPTIONS}
ZERO_MULTIPLIERS = [0] * COLUMN_COUNT
CONST_SLACK = np.array(dual_matrix(ZERO_MULTIPLIERS, True), dtype=float)
OPERATOR = sparse.csc_matrix(np.column_stack([
    np.array(dual_matrix(unit, False), dtype=float).ravel(order="F")
    for unit in np.eye(COLUMN_COUNT)
]))


def weight_vectors(mu):
    points = np.atleast_2d(mu)
    return np.column_stack((np.ones(len(points)), points, 3 * points**2))


def slack_matrix(multipliers):
    return (OPERATOR @ multipliers).reshape((N, N), order="F") + CONST_SLACK


class Dual:
    """Solve the literal dual, with an optional robust fixed-box epigraph."""

    def __init__(self, weak=True, box=False, slack_margin=0., sign_margin=0.,
                 vertices=16):
        self.weak = weak
        self.box = box
        self.slack_margin = slack_margin
        self.sign_margin = sign_margin
        self.y = cp.Variable(COLUMN_COUNT, name="y")
        self.rhs = cp.Parameter((vertices, 13) if box else (1, 13), name="rhs")
        slack = cp.reshape(OPERATOR @ self.y, (N, N), order="F") + CONST_SLACK
        constraints = [slack >> slack_margin * np.eye(N),
                       self.y[SIGNS] >= sign_margin]
        if weak:
            constraints.append(self.y[DROPPED] == 0)
        scores = self.rhs @ self.y[:13]
        if box:
            cap = cp.Variable(name="vertex_cap")
            constraints.append(scores <= cap)
            objective = cp.Minimize(cap)
        else:
            objective = cp.Minimize(scores[0])
        self.problem = cp.Problem(objective, constraints)

    def solve(self, mu, solver="CLARABEL", warm_start=False, **overrides):
        rhs = weight_vectors(mu)
        if self.box and len(rhs) < self.rhs.shape[0]:
            padding = np.repeat(rhs[-1:, :], self.rhs.shape[0] - len(rhs), axis=0)
            rhs = np.concatenate((rhs, padding))
        self.rhs.value = rhs
        options = {**SOLVER_OPTIONS[solver], **overrides}
        result = {"solver": solver, "options": options, "weak": self.weak,
                  "status": None, "value": None}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.problem.solve(solver=solver, warm_start=warm_start, **options)
            if caught:
                result["warnings"] = [str(w.message) for w in caught]
        except cp.SolverError as error:
            result.update(status="solver_error", error=str(error))
            return result
        result["status"] = self.problem.status
        if self.y.value is None:
            return result
        multipliers = np.array(self.y.value)
        z = slack_matrix(multipliers)
        eig = np.linalg.eigvalsh(z)
        stats = self.problem.solver_stats
        scores = rhs @ multipliers[:13]
        result.update(
            value=float(np.max(scores)),
            objective_epigraph=float(self.problem.value),
            multipliers=multipliers.tolist(),
            slack_eigenvalues=eig.tolist(),
            sign_multiplier_min=float(multipliers[SIGNS].min()),
            weak_multiplier_max_abs=float(np.abs(multipliers[DROPPED]).max()),
            solve_time=stats.solve_time,
            iterations=stats.num_iters,
        )
        if solver == "SCS":
            info = stats.extra_stats["info"]
            result["solver_residuals"] = {key: float(info[key]) for key in
                                         ("res_pri", "res_dual", "gap")}
        if self.box:
            result["vertex_values"] = scores[:len(mu)].tolist()
        return result


def pair_to_quad(pair):
    return float(Fraction(pair[0])) + sqrt(3) * float(Fraction(pair[1]))


def locked_slack_record(multipliers):
    eig = np.linalg.eigvalsh(slack_matrix(multipliers))
    return {"slack_eigenvalues": eig.tolist(),
            "kernel_dim_at_1e-7": int(np.count_nonzero(np.abs(eig) <= 1e-7)),
            "sign_multiplier_min": float(np.min(multipliers[SIGNS])),
            "weak_multiplier_max_abs": float(np.max(np.abs(multipliers[DROPPED]))),
            "value": float((weight_vectors(np.full(6, 1 / 3)) @ multipliers[:13])[0])}


def exact_ldl_rank(matrix):
    """Return the rank of a PSD matrix over Q(sqrt(3)), or None."""
    a = [row.copy() for row in matrix]
    rank = 0
    for k in range(len(a)):
        sign = a[k][k].sign()
        if sign < 0:
            return None
        if sign == 0:
            if any(not a[i][k].iszero() for i in range(k + 1, len(a))):
                return None
            continue
        rank += 1
        for i in range(k + 1, len(a)):
            coefficient = a[i][k] / a[k][k]
            for j in range(k + 1, len(a)):
                a[i][j] -= coefficient * a[k][j]
    return rank


def exact_center():
    """An exact center dual independent of the original local polynomial."""
    a = Fraction(1, 4)
    y = [ZERO] * COLUMN_COUNT
    y[0] = R3 - a
    y[1:7] = [1 + a - 2 * R3 / 3] * 6
    y[7:13] = [(R3 - a) / 2] * 6
    forbidden = {(1 + 3 * x + a, 7 + 3 * y + (a - minus) % 3)
                 for x, y, _, minus in CLASSES for a in range(3)}
    for k, (i, j) in enumerate(combinations(range(1, N), 2), 13):
        if (i - 1) // 3 == (j - 1) // 3:
            y[k] = Q3(a) if j < 7 else R3
        elif (i, j) in forbidden:
            y[k] = (3 - R3) / 2
    for offset, own_outcomes in ((79, range(7, 10)), (92, range(10, 13))):
        y[offset] = -R3 / 3
        for i in own_outcomes:
            y[offset + i] = Q3(-1)
    rank = exact_ldl_rank(dual_matrix(y, True))
    exact_value = y[0] + sum(y[1:13], ZERO) / 3
    signs = all(v.sign() >= 0 for v in y[SIGNS])
    removed_are_zero = all(v.iszero() for v in y[DROPPED])
    numeric = locked_slack_record(np.array([float(v) for v in y]))
    numeric.update(
        exact_rank=rank,
        exact_kernel_dim=N - rank if rank is not None else None,
        exact_value_as_rational_plus_sqrt3_times_rational=
            [str(exact_value.a), str(exact_value.b)],
        exact_value_is_T_star=exact_value == Q3(2, Fraction(2, 3)),
        exact_signs_nonnegative=signs,
        exact_removed_multipliers_zero=removed_are_zero,
        multipliers=[[str(v.a), str(v.b)] for v in y],
    )
    return numeric


def local_family_check(source):
    """Check what zeroing does to the published polynomial in its own basis."""
    deltas = range(4)
    basis_exact = [[Q3(*map(Fraction, pair)) for pair in row] for row in source["basis"]]
    basis = np.array([[float(v) for v in row] for row in basis_exact])
    result = {}
    for weak in (False, True):
        const_exact = [Q3(*map(Fraction, pair)) for pair in source["constant"]]
        linear = np.array([[pair_to_quad(pair) for pair in row] for row in source["linear"]])
        quadratic = np.array([[float(Fraction(v)) for v in row] for row in source["quadratic"]])
        if weak:
            const_exact[DROPPED] = [ZERO] * 6
            linear[:, DROPPED] = quadratic[:, DROPPED] = 0
        const = np.array([float(v) for v in const_exact])
        transformed_exact = matmul(
            matmul(transpose(basis_exact), dual_matrix(const_exact, True)), basis_exact)
        exact_kk_zero = all(transformed_exact[i][j].iszero()
                            for i, j in product(range(8, N), repeat=2))
        exact_cross = [(i, j, abs(float(transformed_exact[i][j])))
                       for i in range(8, N) for j in range(8)
                       if not transformed_exact[i][j].iszero()]
        witness = None
        if exact_cross and exact_kk_zero:
            i, j, _ = max(exact_cross, key=lambda entry: entry[2])
            entry = transformed_exact[i][j]
            witness = {"row": i, "col": j, "offdiag": float(entry),
                       "principal_2x2_determinant_is_strictly_negative": (-entry**2).sign() < 0}
        z0 = basis.T @ slack_matrix(const) @ basis
        z1 = np.array([basis.T @ (slack_matrix(y) - CONST_SLACK) @ basis for y in linear])
        z2 = dict(zip(PAIRS, [basis.T @ (slack_matrix(y) - CONST_SLACK) @ basis
                              for y in quadratic]))
        z1_cross = np.hstack([z[:8, 8:] for z in z1])
        z2_kernel = np.block([[z2[min(i, j), max(i, j)][8:, 8:]
                               for j in deltas] for i in deltas])
        block = np.block([[z0[:8, :8], z1_cross], [z1_cross.T, z2_kernel]])
        result["zeroed" if weak else "published"] = {
            "constant_kernel_rows_max_abs": float(np.max(np.abs(z0[8:, :]))),
            "constant_kernel_kernel_exact_zero": exact_kk_zero,
            "constant_kernel_range_exact_zero": not exact_cross,
            "constant_indefinite_exact_witness": witness,
            "linear_kernel_kernel_max_abs": float(np.max(np.abs(z1[:, 8:, 8:]))),
            "scaled_28x28_min_eigenvalue": float(np.linalg.eigvalsh(block)[0]),
            "constant_exact_rank_if_psd": exact_ldl_rank(dual_matrix(const_exact, True)),
        }
    return result


def rational_box_witness(multipliers, corners, include_vertices=True):
    denominator = 10**12
    y = [Fraction(round(value * denominator), denominator) for value in multipliers]
    y[DROPPED] = [Fraction(0)] * 6
    exact_scores = [
        y[0] + sum(y[i + 1] * q + 3 * y[i + 7] * q * q
                   for i, q in enumerate(mu))
        for mu in corners
    ]
    cap = max(exact_scores)
    signed = all(t >= 0 for t in y[SIGNS])
    pd = positive_rational(dual_matrix(y, True))
    below = cap <= 2 or 3 * (cap - 2)**2 < 4
    result = {"max_vertex_rational": str(cap), "max_vertex_float": float(cap),
              "signs_nonnegative": signed, "slack_positive_definite": pd,
              "max_vertex_below_T_star": below, "valid": signed and pd and below,
              "multipliers": [str(t) for t in y]}
    if include_vertices:
        result["rational_vertex_values"] = [str(score) for score in exact_scores]
    return result


def rational_vertices(lo, hi):
    return [(a, b, 1 - a - b, c, d, 1 - c - d)
            for a, b, c, d in product(*zip(map(Fraction, lo), map(Fraction, hi)))]


def clipped_vertices(lo, hi):
    """Exact vertices of the original dyadic box intersected with the two simplices."""
    lo, hi = list(map(Fraction, lo)), list(map(Fraction, hi))
    settings = []
    for k in (0, 2):
        a0, b0 = lo[k:k + 2]
        a1, b1 = hi[k:k + 2]
        candidates = set(product((a0, a1), (b0, b1)))
        candidates.update((a, 1 - a) for a in (a0, a1))
        candidates.update((1 - b, b) for b in (b0, b1))
        settings.append(sorted((a, b, 1 - a - b) for a, b in candidates
                               if a0 <= a <= a1 and b0 <= b <= b1 and a + b <= 1))
    return [one + two for one, two in product(*settings)]


def adaptive_exact_box(lo, hi, solver, remaining_depth, include_vertices=False):
    """Build a deterministic longest-edge split tree with rational leaf duals."""
    corners = clipped_vertices(lo, hi)
    if not corners:
        return {"empty_physical_intersection": True}
    fit = solver.solve(np.array(corners, dtype=float))
    attempt = {"status": fit["status"], "vertex_cap": fit["value"], "vertex_count": len(corners)}
    if fit["value"] is not None and fit["value"] < T_STAR:
        witness = rational_box_witness(fit["multipliers"], corners, include_vertices)
        if witness["valid"]:
            return {**attempt, "rounded_exact": witness}
    if remaining_depth == 0:
        return {**attempt, "unresolved": True}
    axis = max(range(4), key=lambda k: hi[k] - lo[k])
    mid = (lo[axis] + hi[axis]) / 2
    left_hi = hi[:axis] + (mid,) + hi[axis + 1:]
    right_lo = lo[:axis] + (mid,) + lo[axis + 1:]
    return {**attempt, "split_axis": axis, "midpoint": str(mid),
            "left": adaptive_exact_box(lo, left_hi, solver, remaining_depth - 1),
            "right": adaptive_exact_box(right_lo, hi, solver, remaining_depth - 1)}


def exact_tree_summary(tree, depth=0):
    if "split_axis" in tree:
        a = exact_tree_summary(tree["left"], depth + 1)
        b = exact_tree_summary(tree["right"], depth + 1)
        return {"leaves": a["leaves"] + b["leaves"],
                "splits": 1 + a["splits"] + b["splits"],
                "depth": max(a["depth"], b["depth"]),
                "largest_exact_leaf_cap": max(a["largest_exact_leaf_cap"],
                                              b["largest_exact_leaf_cap"], key=Fraction),
                "valid": a["valid"] and b["valid"]}
    if "rounded_exact" in tree:
        witness = tree["rounded_exact"]
        return {"leaves": 1, "splits": 0, "depth": depth, "valid": witness["valid"],
                "largest_exact_leaf_cap": witness["max_vertex_rational"]}
    return {"leaves": 0, "splits": 0, "depth": depth,
            "valid": tree.get("empty_physical_intersection", False),
            "largest_exact_leaf_cap": "0"}


def verify_certificate_tree(tree, lo, hi, *, full_box=True):
    """Verify subdivision, primal domain and dual bounds from exact recorded data."""
    if "split_axis" in tree:
        k = tree["split_axis"]
        mid = Fraction(tree["midpoint"])
        if not (0 <= k < 4 and lo[k] < mid < hi[k]):
            return False
        left_hi = hi[:k] + (mid,) + hi[k + 1:]
        right_lo = lo[:k] + (mid,) + lo[k + 1:]
        return (verify_certificate_tree(tree["left"], lo, left_hi, full_box=False) and
                verify_certificate_tree(tree["right"], right_lo, hi, full_box=False))
    corners = rational_vertices(lo, hi) if full_box else clipped_vertices(lo, hi)
    if tree.get("empty_physical_intersection", False):
        return not corners
    if not corners or "rounded_exact" not in tree:
        return False
    record = tree["rounded_exact"]
    y = [Fraction(t) for t in record["multipliers"]]
    cap = max(y[0] + sum(y[i + 1] * q + 3 * y[i + 7] * q * q
                         for i, q in enumerate(mu)) for mu in corners)
    return (all(v == 0 for v in y[DROPPED]) and all(v >= 0 for v in y[SIGNS])
            and positive_rational(dual_matrix(y, True))
            and cap == Fraction(record["max_vertex_rational"])
            and (cap <= 2 or 3 * (cap - 2)**2 < 4))


def verify_source_cover(data):
    """Reconstruct the source partition and radius with rational arithmetic."""
    outer = {(tuple(map(Fraction, lo)), tuple(map(Fraction, hi)))
             for lo, hi, _ in data["outer"]}
    inner = {(tuple(map(Fraction, lo)), tuple(map(Fraction, hi)))
             for lo, hi in data["inner"]}
    leaves, visited = outer | inner, set()
    radius_squared = max(sum((v - Fraction(1, 3))**2 for v in mu)
                         for lo, hi in inner for mu in rational_vertices(lo, hi))
    depth_limit = 64

    def visit(lo, hi, depth):
        if (lo, hi) in leaves:
            visited.add((lo, hi))
            return True
        if lo[0] + lo[1] >= 1 or lo[2] + lo[3] >= 1:
            return True
        if depth == depth_limit:
            return False
        axis = max(range(4), key=lambda i: hi[i] - lo[i])
        mid = (lo[axis] + hi[axis]) / 2
        left_hi = hi[:axis] + (mid,) + hi[axis + 1:]
        right_lo = lo[:axis] + (mid,) + lo[axis + 1:]
        return visit(lo, left_hi, depth + 1) and visit(right_lo, hi, depth + 1)

    starts = product(range(4), repeat=4)
    covered = all(visit(tuple(Fraction(i, 4) for i in cell),
                        tuple(Fraction(i + 1, 4) for i in cell), 0) for cell in starts)
    count_verified = (len(leaves) == len(data["outer"]) + len(data["inner"])
                      and len(visited) == len(leaves))
    return {"exact_combinatorial_coverage": covered and count_verified,
            "outer_boxes": len(outer), "inner_boxes": len(inner),
            "inner_max_squared_radius": str(radius_squared),
            "inner_max_radius": sqrt(float(radius_squared)),
            "inner_within_radius_1_over_125": radius_squared <= Fraction(1, 125)**2}


def box_samples(data):
    center = np.full(6, 1 / 3)
    inner = []
    for index, (lo, hi, _) in enumerate(data["outer"]):
        points = np.array(rational_vertices(lo, hi), dtype=float)
        minimum = np.min(np.linalg.norm(points - center, axis=1))
        inner.append((minimum, index))
    near = [index for _, index in sorted(inner)[:5]]
    return list(dict.fromkeys([0, 15, 100, 250, 500, 750, 857, *near]))


def run(all_boxes=True):
    center = np.full(6, 1 / 3)
    local = json.loads((CERTIFICATE / "local.json").read_text())
    source_y0 = np.array([pair_to_quad(pair) for pair in local["constant"]])
    zeroed_y0 = source_y0.copy()
    zeroed_y0[DROPPED] = 0
    optimizers = {
        "strong_center_clarabel": Dual(weak=False).solve(center),
        "strong_center_scs": Dual(weak=False).solve(center, solver="SCS"),
        "weak_center_clarabel": Dual().solve(center),
        "weak_center_scs": Dual().solve(center, solver="SCS"),
    }
    result = {
        "T_star": T_STAR,
        "solver_options": SOLVER_OPTIONS,
        "kernel_threshold": 1e-7,
        "source_y0": locked_slack_record(source_y0),
        "source_y0_zeroed": locked_slack_record(zeroed_y0),
        "exact_weak_y0": exact_center(),
        "published_local_family": local_family_check(local),
        "center": optimizers,
        "boxes": [],
    }
    for record in optimizers.values():
        if record.get("slack_eigenvalues") is not None:
            record["kernel_dim_at_1e-7"] = int(sum(
                abs(v) <= 1e-7 for v in record["slack_eigenvalues"]))
    data = json.loads((CERTIFICATE / "boxes.json").read_text())
    robust = Dual(box=True, slack_margin=1e-7, sign_margin=1e-8)
    fallback = Dual(box=True, slack_margin=1e-6, sign_margin=1e-7)
    literal = Dual(box=True)
    clipped = Dual(box=True, slack_margin=1e-7, sign_margin=1e-8, vertices=25)
    sample = box_samples(data)
    outer_records = []
    clipped_records = []
    trees = []
    for index in (range(len(data["outer"])) if all_boxes else sample):
        lo, hi, strong_y = data["outer"][index]
        corners = rational_vertices(lo, hi)
        corners_f = np.array(corners, dtype=float)
        shape = {"index": index, "lo": lo, "hi": hi,
                 "corners_in_Delta3_times_Delta3": int(np.sum(np.min(corners_f, axis=1) >= 0))}
        box_result = robust.solve(corners_f)
        if (box_result["value"] is None or
                min(box_result["slack_eigenvalues"]) < 1e-9 or
                box_result["sign_multiplier_min"] < 1e-9):
            box_result = fallback.solve(corners_f)
        outer_records.append({
            "index": index, "status": box_result["status"], "vertex_cap": box_result["value"],
            "min_slack_eigenvalue": min(box_result.get("slack_eigenvalues", [float("inf")]))
                if box_result["value"] is not None else None,
            "min_sign_multiplier": box_result.get("sign_multiplier_min"),
            "max_removed_multiplier_abs": box_result.get("weak_multiplier_max_abs"),
        })
        raw_witness = None
        if box_result["value"] is not None and box_result["value"] < T_STAR:
            raw_witness = rational_box_witness(box_result["multipliers"], corners,
                                               include_vertices=index in sample)
        if raw_witness is None or not raw_witness["valid"]:
            clipped_corners = clipped_vertices(lo, hi)
            clipped_result = clipped.solve(np.array(clipped_corners, dtype=float))
            clipped_entry = {
                "index": index, "vertex_count": len(clipped_corners),
                "vertex_cap": clipped_result["value"], "status": clipped_result["status"],
                "min_slack_eigenvalue": min(clipped_result["slack_eigenvalues"])
                    if clipped_result["value"] is not None else None,
                "min_sign_multiplier": clipped_result.get("sign_multiplier_min"),
                "max_removed_multiplier_abs": clipped_result.get("weak_multiplier_max_abs"),
            }
            if clipped_result["value"] is not None and clipped_result["value"] < T_STAR:
                clipped_entry["rounded_exact"] = rational_box_witness(
                    clipped_result["multipliers"], clipped_corners)
            clipped_records.append(clipped_entry)
            if clipped_entry.get("rounded_exact", {}).get("valid", False):
                tree = clipped_entry
            else:
                tree = adaptive_exact_box(tuple(map(Fraction, lo)), tuple(map(Fraction, hi)),
                                          clipped, remaining_depth=6)
            full_box = False
        else:
            tree = {"rounded_exact": raw_witness}
            full_box = True
        trees.append({"index": index, "full_box": full_box, "tree": tree})
        if index not in sample:
            continue
        shape["robust_weak"] = box_result
        if raw_witness is not None:
            shape["rounded_exact"] = raw_witness
        if box_result["value"] is None or box_result["value"] >= T_STAR:
            shape["literal_weak"] = literal.solve(corners_f)
        original = np.array([float(Fraction(v)) for v in strong_y])
        shape["source_strong_vertex_cap"] = float(np.max(weight_vectors(corners_f) @ original[:13]))
        original[DROPPED] = 0.
        shape["source_zeroed_slack_min_eigenvalue"] = float(np.linalg.eigvalsh(slack_matrix(original))[0])
        result["boxes"].append(shape)
    all_verified = True
    tree_stats = []
    for entry in trees:
        lo, hi, _ = data["outer"][entry["index"]]
        valid = verify_certificate_tree(entry["tree"], tuple(map(Fraction, lo)),
                                        tuple(map(Fraction, hi)), full_box=entry["full_box"])
        all_verified &= valid
        stats = exact_tree_summary(entry["tree"])
        stats["largest_exact_leaf_cap"] = float(Fraction(stats["largest_exact_leaf_cap"]))
        tree_stats.append(stats)
    result["outer"] = {
        "all_requested": all_boxes,
        "robust_slack_margin": robust.slack_margin,
        "robust_sign_margin": robust.sign_margin,
        "fallback_slack_margin": fallback.slack_margin,
        "fallback_sign_margin": fallback.sign_margin,
        "records": outer_records,
        "failed_raw_caps_clipped_to_physical_domain": clipped_records,
        "exact_witnesses": trees,
        "source_cover": verify_source_cover(data),
        "exact_witnesses_summary": {
            "verifier_passed": all_verified,
            "boxes_verified": sum(s["valid"] for s in tree_stats),
            "raw_fixed_witnesses": sum(e["full_box"] for e in trees),
            "leaves": sum(s["leaves"] for s in tree_stats),
            "splits": sum(s["splits"] for s in tree_stats),
            "max_tree_depth": max(s["depth"] for s in tree_stats),
            "largest_exact_leaf_cap": max(s["largest_exact_leaf_cap"] for s in tree_stats),
        },
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-only", action="store_true", help="solve 12 boxes instead of all 858")
    args = parser.parse_args()
    result = run(all_boxes=not args.samples_only)
    path = HERE / "outer.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, rec in result["center"].items():
        print(key, rec["status"], rec["value"], rec.get("kernel_dim_at_1e-7"))
    for box in result["boxes"]:
        print("box", box["index"], box["robust_weak"]["value"],
              box.get("rounded_exact", {}).get("valid"))
    records = result["outer"]["records"]
    print("outer numerical caps below T*", sum(r["vertex_cap"] is not None and
          r["vertex_cap"] < T_STAR for r in records), "/", len(records))
    clipped = result["outer"]["failed_raw_caps_clipped_to_physical_domain"]
    print("clipped numerical caps below T*", sum(r["vertex_cap"] is not None and
          r["vertex_cap"] < T_STAR for r in clipped), "/", len(clipped))
    print("Exact rational outer witness checks:", result["outer"]["exact_witnesses_summary"])
    print(f"Wrote {path.name}", flush=True)


if __name__ == "__main__":
    main()
