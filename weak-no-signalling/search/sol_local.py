#!/usr/bin/env python3
"""Generate and verify a restricted quadratic dual near the uniform weights."""
import argparse
from fractions import Fraction as F
from itertools import product
import json

import cvxpy as cp
import numpy as np
from scipy.linalg import qr

from sol_dual import HERE, N, COLUMN_COUNT, OPERATOR, Q3, ZERO, exact_center, slack_matrix
from quadratic import matmul, transpose, ldl_pd
from verify import PAIRS, TANGENTS, check, check_attainment, dual_matrix
from verify import lower_eigenvalue, norm_upper, read, read_q

Y_SIGNED = range(7, 79)
Y_DROPPED = list(range(106, 112))
COORDS = range(4)
RANGE = range(8)
KERNEL = range(8, N)
CENTER_RHS = [Q3(1)] + [Q3(F(1, 3))] * 12
RHO = F(1, 125)
CONE_MARGIN = F(29, 200)
OBJECTIVE_MARGIN = F(59, 200)


def b0(y):
    return sum((a * b for a, b in zip(CENTER_RHS, y)), ZERO)


def b1(i, y):
    return sum(((y[1 + k] + 2 * y[7 + k]) * t
                for k, t in enumerate(TANGENTS[i])), ZERO)


def b2(i, j, y):
    return sum((3 * y[7 + k] * TANGENTS[i][k] * TANGENTS[j][k]
                for k in range(6)), ZERO)


def fit_quadratic_dual(y0, g, inactive):
    """Optimize the Frobenius bounds used in the exact scaled matrix argument."""
    center = np.array([float(v) for v in y0])
    basis = np.array([[float(v) for v in row] for row in g])
    proj = np.column_stack([
        (basis.T @ a.reshape((N, N), order="F") @ basis).ravel(order="F")
        for a in OPERATOR.toarray().T
    ])
    active = sorted(set(Y_SIGNED) - set(inactive))
    y1 = cp.Variable((COLUMN_COUNT, 4))
    y2 = cp.Variable((COLUMN_COUNT, len(PAIRS)))
    pair_index = {pair: i for i, pair in enumerate(PAIRS)}

    def affine(y):
        return cp.reshape(proj @ y, (N, N), order="F")

    def second(i, j):
        return y2[:, pair_index[min(i, j), max(i, j)]]

    z0 = basis.T @ slack_matrix(center) @ basis
    z1 = [affine(y1[:, i]) for i in COORDS]
    z2 = {(i, j): affine(second(i, j)) for i, j in product(COORDS, repeat=2)}
    c0 = np.array([float(v) for v in CENTER_RHS])
    tau = np.array(TANGENTS)
    d1 = np.column_stack((np.zeros(4), tau, 2 * tau))
    d2 = {(i, j): np.r_[np.zeros(7), 3 * tau[i] * tau[j]]
          for i, j in product(COORDS, repeat=2)}
    cons = [
        y1[Y_DROPPED] == 0, y2[Y_DROPPED] == 0,
        y1[inactive] == 0, c0 @ y1[:13] == 0,
    ]
    cons.extend(z[8:, 8:] == 0 for z in z1)
    cross = cp.hstack([z[:8, 8:] for z in z1])
    kernel_quad = cp.bmat([[z2[i, j][8:, 8:] for j in COORDS] for i in COORDS])
    cons.append(cp.bmat([[z0[:8, :8], cross], [cross.T, kernel_quad]]) >> .15 * np.eye(28))
    objective_quad = cp.bmat([[
        cp.reshape(c0 @ second(i, j)[:13] + (d1[i] @ y1[:13, j] + d1[j] @ y1[:13, i]) / 2
                   + d2[i, j] @ center[:13], (1, 1), order="F")
        for j in COORDS] for i in COORDS])
    cons.append(objective_quad << -.30 * np.eye(4))
    for k in inactive:
        sign_quad = cp.bmat([[cp.reshape(second(i, j)[k], (1, 1), order="F")
                              for j in COORDS] for i in COORDS])
        cons.append(sign_quad >> 1e-5 * np.eye(4))
    e1 = cp.norm(cp.hstack([cp.vec(z[:8, :8], order="F") for z in z1]))
    e2 = cp.norm(cp.hstack([cp.vec(z[:8, :8], order="F") for z in z2.values()]))
    off = cp.norm(cp.hstack([cp.vec(z[:8, 8:], order="F") for z in z2.values()]))
    r3 = cp.norm(cp.hstack([
        d1[i] @ second(j, k)[:13] + d2[i, j] @ y1[:13, k]
        for i, j, k in product(COORDS, repeat=3)
    ]))
    r4 = cp.norm(cp.hstack([
        d2[i, j] @ second(k, l)[:13] for i, j, k, l in product(COORDS, repeat=4)
    ]))
    p = cp.Problem(cp.Minimize(e1 + off + .05 * e2 + .025 * r3 + .0001 * r4
                               + .02 * cp.norm(y1[active], "fro")), cons)
    opts = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9, "max_iter": 300}
    p.solve(solver="CLARABEL", **opts)
    if p.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"Local quadratic SDP: {p.status}")
    fit = {"solver": "CLARABEL", "options": opts, "status": p.status,
           "objective": float(p.value), "iterations": p.solver_stats.num_iters,
           "solve_time": p.solver_stats.solve_time,
           "fitted_cone_margin": .15, "fitted_objective_margin": .30}
    return y1.value.T, y2.value.T, fit


def round_to(value, denominator):
    return F(round(float(value) * denominator), denominator)


def solve_exact_square(a, rhs):
    """Exact elimination with row pivots over Q(sqrt(3))."""
    m = [row.copy() + [h] for row, h in zip(a, rhs)]
    n = len(m)
    for j in range(n):
        pivot = next(i for i in range(j, n) if not m[i][j].iszero())
        m[j], m[pivot] = m[pivot], m[j]
        divisor = m[j][j]
        m[j] = [v / divisor for v in m[j]]
        for i in range(n):
            if i == j or m[i][j].iszero():
                continue
            factor = m[i][j]
            m[i] = [left - factor * right for left, right in zip(m[i], m[j])]
    return [row[-1] for row in m]


def repair_linear(linear, g, inactive):
    """Rationalize free coefficients and solve exact kernel constraints for pivots."""
    forbidden = set(inactive) | set(Y_DROPPED)
    allowed = sorted(set(range(COLUMN_COUNT)) - forbidden)
    k = [row[8:] for row in g]
    kt = transpose(k)
    columns = []
    for j in allowed:
        unit = [ZERO] * COLUMN_COUNT
        unit[j] = Q3(1)
        proj = matmul(matmul(kt, dual_matrix(unit, False)), k)
        columns.append([b0(unit)] + [proj[i][l] for i in range(5) for l in range(i, 5)])
    exact = transpose(columns)
    numeric = np.array([[float(v) for v in row] for row in exact])
    _, r, row_order = qr(numeric.T, pivoting=True, mode="economic")
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-8))
    rows = row_order[:rank]
    _, _, col_order = qr(numeric[rows], pivoting=True, mode="economic")
    pivots = col_order[:rank]
    free = sorted(set(range(len(allowed))) - set(pivots))
    square = [[exact[i][j] for j in pivots] for i in rows]
    repaired = []
    for direction in linear:
        vals = [Q3(round_to(direction[j], 10**9)) for j in allowed]
        rhs = [-sum((exact[i][j] * vals[j] for j in free), ZERO) for i in rows]
        for j, value in zip(pivots, solve_exact_square(square, rhs)):
            vals[j] = value
        check(all(sum((coef * val for coef, val in zip(row, vals)), ZERO).iszero()
                  for row in exact), "exact repair of the linear coefficients")
        full = [ZERO] * COLUMN_COUNT
        for j, value in zip(allowed, vals):
            full[j] = value
        repaired.append(full)
    return repaired, rank


def verify_local(data):
    """Check the packed artifact using exact Q(sqrt(3)) and rational PSD bounds."""
    g = [[read_q(pair) for pair in row] for row in data["basis"]]
    y0 = [read_q(pair) for pair in data["constant"]]
    y1 = [[read_q(pair) for pair in row] for row in data["linear"]]
    y2 = {key: [Q3(F(value)) for value in row]
          for key, row in zip(PAIRS, data["quadratic"], strict=True)}
    check(all(len(row) == COLUMN_COUNT for row in [y0, *y1, *y2.values()]),
          "dual coefficient count")
    check(len(y1) == 4, "linear coefficient count")
    check(all(row[k].iszero() for row in [y0, *y1, *y2.values()] for k in Y_DROPPED),
          "weak no-signalling coordinates must vanish identically")
    gt = transpose(g)
    lower_eigenvalue(matmul(gt, g), F(1, 2))

    def project(y, include_objective=False):
        return matmul(matmul(gt, dual_matrix(y, include_objective)), g)

    def second(i, j):
        return y2[min(i, j), max(i, j)]

    z0 = project(y0, True)
    z1 = [project(y) for y in y1]
    z2 = {(i, j): project(second(i, j)) for i, j in product(COORDS, repeat=2)}
    check(all(z0[k][l].iszero() for k in KERNEL for l in range(N)), "constant kernel")
    check(all(z[k][l].iszero() for z in z1 for k, l in product(KERNEL, repeat=2)),
          "linear kernel-kernel block")
    big = [z0[k][:8] + [z1[i][k][l] for i in COORDS for l in KERNEL] for k in RANGE]
    big += [[z1[i][k][l] for k in RANGE] + [z2[i, j][l][m] for j in COORDS for m in KERNEL]
            for i in COORDS for l in KERNEL]
    lower_eigenvalue(big, CONE_MARGIN)

    check(b0(y0) == Q3(2, F(2, 3)), "constant objective")
    check(all((b0(y1[i]) + b1(i, y0)).iszero() for i in COORDS), "linear objective")
    neg_q = [[-b0(second(i, j)) - (b1(i, y1[j]) + b1(j, y1[i])) / 2 - b2(i, j, y0)
              for j in COORDS] for i in COORDS]
    lower_eigenvalue(neg_q, OBJECTIVE_MARGIN)
    e1 = norm_upper(z1[i][k][l] for i in COORDS for k, l in product(RANGE, repeat=2))
    e2 = norm_upper(z2[i, j][k][l] for i, j in z2 for k, l in product(RANGE, repeat=2))
    off = norm_upper(z2[i, j][k][l] for i, j in z2 for k in RANGE for l in KERNEL)
    r3 = norm_upper(b1(i, second(j, k)) + b2(i, j, y1[k])
                    for i, j, k in product(COORDS, repeat=3))
    r4 = norm_upper(b2(i, j, second(k, l)) for i, j, k, l in product(COORDS, repeat=4))
    cone_slack = CONE_MARGIN - RHO * (e1 + off) - RHO**2 * e2
    strict_coefficient = OBJECTIVE_MARGIN - RHO * r3 - RHO**2 * r4
    check(cone_slack > 0 and strict_coefficient > 0, "positive remainder margins")
    for k in Y_SIGNED:
        if y0[k].iszero():
            matrix = [[second(i, j)[k] for j in COORDS] for i in COORDS]
            check(all(y[k].iszero() for y in y1) and ldl_pd(matrix), "inactive sign")
        else:
            lin = norm_upper(row[k] for row in y1)
            quad = norm_upper(second(i, j)[k] for i, j in product(COORDS, repeat=2))
            check((y0[k] - RHO * lin - RHO**2 * quad).sign() > 0, "active sign")
    diag = (2, 6, 2, 6)
    check(all(sum(a * b for a, b in zip(TANGENTS[i], TANGENTS[j]))
              == (diag[i] if i == j else 0) for i, j in product(COORDS, repeat=2)),
          "tangent metric")
    check(all(sum(t[:3]) == 0 and sum(t[3:]) == 0 for t in TANGENTS), "simplex tangent")
    return {
        "exact_verified": True, "coordinate_radius": str(RHO),
        "basis_metric_diag": list(diag),
        "covers_mu_ball_of_radius_1_over_125": True,
        "cone_margin": str(CONE_MARGIN), "objective_margin": str(OBJECTIVE_MARGIN),
        "remainder_upper_bounds": dict(zip(("e1", "e2", "off", "r3", "r4"),
                                           map(str, (e1, e2, off, r3, r4)))),
        "cone_slack": str(cone_slack), "strict_objective_coefficient": str(strict_coefficient),
    }


def pair_json(value):
    return [str(value.a), str(value.b)]


def run():
    basis = read("local.json")["basis"]
    exact_basis = [[read_q(pair) for pair in row] for row in basis]
    center = exact_center()
    y0 = [read_q(pair) for pair in center["multipliers"]]
    inactive = [i for i in Y_SIGNED if y0[i].iszero()]
    y1_float, y2_float, fit = fit_quadratic_dual(y0, exact_basis, inactive)
    y1, rank = repair_linear(y1_float, exact_basis, inactive)
    y2 = [[str(F(0) if i in Y_DROPPED else round_to(v, 10**10))
           for i, v in enumerate(row)] for row in y2_float]
    result = {"basis": basis, "constant": center["multipliers"],
              "linear": [[pair_json(v) for v in row] for row in y1], "quadratic": y2,
              "fit": fit, "exact_linear_system_rank": rank}
    result["verification"] = verify_local(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify the stored rational certificate without fitting an SDP")
    args = parser.parse_args()
    out = HERE / "local.json"
    if args.verify_only:
        verification = verify_local(json.loads(out.read_text(encoding="utf-8")))
    else:
        result = run()
        verification = result["verification"]
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    check_attainment()
    print("Weak local dual:", verification, flush=True)


if __name__ == "__main__":
    main()
