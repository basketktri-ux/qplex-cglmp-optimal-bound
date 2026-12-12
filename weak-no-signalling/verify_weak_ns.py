#!/usr/bin/env python3
"""
Independent exact-arithmetic verifier for the weak no-signalling CGLMP bound
I_3 <= T* = 2 + 2/sqrt(3) in the d=3 Gupta-Pienaar qplex model.

Written completely from scratch using ONLY the Python 3 standard library
(json, fractions, math, itertools, pathlib, sys, time) based solely on the
mathematical definitions in paper/main.tex.
Never trusts any precomputed summary/valid flags in JSON files.
"""

import json
import math
import sys
import time
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path


# ============================================================================
# 1. Exact Arithmetic over Q(sqrt(3)) and Complex Q(sqrt(3))
# ============================================================================

class QSqrt3:
    """Exact element a + b*sqrt(3) with a, b in Q (Fraction)."""
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a = a if isinstance(a, Fraction) else Fraction(a)
        self.b = b if isinstance(b, Fraction) else Fraction(b)

    @staticmethod
    def from_pair(pair):
        return QSqrt3(Fraction(pair[0]), Fraction(pair[1]))

    def __repr__(self):
        return f"QSqrt3({self.a}, {self.b})"

    def fmt(self):
        if self.b == 0:
            return str(self.a)
        if self.a == 0:
            return f"({self.b})*sqrt(3)"
        sign = "+" if self.b > 0 else "-"
        return f"{self.a} {sign} {abs(self.b)}*sqrt(3)"

    def to_float(self):
        return float(self.a) + float(self.b) * math.sqrt(3.0)

    def is_zero(self):
        return self.a == 0 and self.b == 0

    def __add__(self, other):
        if isinstance(other, QSqrt3):
            return QSqrt3(self.a + other.a, self.b + other.b)
        return QSqrt3(self.a + other, self.b)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, QSqrt3):
            return QSqrt3(self.a - other.a, self.b - other.b)
        return QSqrt3(self.a - other, self.b)

    def __rsub__(self, other):
        if isinstance(other, QSqrt3):
            return QSqrt3(other.a - self.a, other.b - self.b)
        return QSqrt3(other - self.a, -self.b)

    def __neg__(self):
        return QSqrt3(-self.a, -self.b)

    def __mul__(self, other):
        if isinstance(other, QSqrt3):
            return QSqrt3(
                self.a * other.a + 3 * self.b * other.b,
                self.a * other.b + self.b * other.a,
            )
        return QSqrt3(self.a * other, self.b * other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def inv(self):
        denom = self.a * self.a - 3 * self.b * self.b
        if denom == 0:
            raise ZeroDivisionError("Division by zero in Q(sqrt(3))")
        return QSqrt3(self.a / denom, -self.b / denom)

    def __truediv__(self, other):
        if isinstance(other, QSqrt3):
            return self * other.inv()
        return QSqrt3(self.a / other, self.b / other)

    def sign(self):
        """Exact sign in {-1, 0, +1} of a + b*sqrt(3) in R."""
        a, b = self.a, self.b
        if a == 0 and b == 0:
            return 0
        if a >= 0 and b >= 0:
            return 1
        if a <= 0 and b <= 0:
            return -1
        # Opposite nonzero signs: compare a^2 vs 3*b^2 (never equal since sqrt(3) irrational)
        lhs = a * a
        rhs = 3 * b * b
        if a > 0:
            # a > 0, b < 0: a + b*sqrt(3) > 0 iff a^2 > 3*b^2
            return 1 if lhs > rhs else -1
        else:
            # a < 0, b > 0: a + b*sqrt(3) > 0 iff 3*b^2 > a^2
            return 1 if rhs > lhs else -1

    def __eq__(self, other):
        if isinstance(other, QSqrt3):
            return self.a == other.a and self.b == other.b
        return self.a == other and self.b == 0

    def __lt__(self, other):
        return (self - other).sign() < 0

    def __le__(self, other):
        return (self - other).sign() <= 0

    def __gt__(self, other):
        return (self - other).sign() > 0

    def __ge__(self, other):
        return (self - other).sign() >= 0


Q0 = QSqrt3(0, 0)
Q1 = QSqrt3(1, 0)
T_STAR = QSqrt3(2, Fraction(2, 3))  # 2 + 2/sqrt(3) = 2 + (2/3)*sqrt(3)


class CQSqrt3:
    """Exact complex number re + i*im with re, im in Q(sqrt(3))."""
    __slots__ = ("re", "im")

    def __init__(self, re, im=Q0):
        self.re = re if isinstance(re, QSqrt3) else QSqrt3(re)
        self.im = im if isinstance(im, QSqrt3) else QSqrt3(im)

    def __add__(self, other):
        return CQSqrt3(self.re + other.re, self.im + other.im)

    def __mul__(self, other):
        return CQSqrt3(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )

    def conj(self):
        return CQSqrt3(self.re, -self.im)


def cert_round_qsqrt3(x: QSqrt3, grid_den: int = 10**9) -> Fraction:
    """
    Round x in Q(sqrt(3)) to nearest multiple of 1/grid_den using exact integer
    sqrt(3) scaling (no reliance on float accuracy for large rationals).
    Returns r in Q; caller certifies |x - r| in exact Q(sqrt(3)).
    """
    # Compute floor(sqrt(3) * 10^30) exactly via math.isqrt
    scale = 10**30
    s3_int = math.isqrt(3 * scale * scale)
    # Approximate x * grid_den as a rational using s3_int / scale
    approx = x.a * grid_den + x.b * grid_den * Fraction(s3_int, scale)
    n = round(approx)
    return Fraction(n, grid_den)


def cert_sqrt_upper(val, grid_den: int = 10**6) -> Fraction:
    """
    Given exact nonnegative val (Fraction or QSqrt3), return a rational U >= 0
    and CERTIFY in exact arithmetic that val <= U^2.
    """
    if isinstance(val, QSqrt3):
        if val.sign() < 0:
            raise ValueError(f"Negative value inside sqrt: {val}")
        if val.is_zero():
            return Fraction(0)
        # Upper-bound val by a rational first with ultra-tight 10^-22 cushion
        r = cert_round_qsqrt3(val, 10**24)
        eps = Fraction(1, 10**22)
        if not (val <= QSqrt3(r + eps)):
            # Fallback generous bump if ever needed
            r_up = Fraction(math.ceil(val.to_float() * 10**9) + 10, 10**9)
        else:
            r_up = r + eps
        if r_up < 0:
            r_up = Fraction(0)
    else:
        if val < 0:
            raise ValueError(f"Negative rational inside sqrt: {val}")
        if val == 0:
            return Fraction(0)
        r_up = val

    # Exact integer ceiling of sqrt(r_up) * grid_den:
    # Need n / grid_den >= sqrt(p / q)  <=>  n^2 * q >= p * grid_den^2
    p, q = r_up.numerator, r_up.denominator
    target = p * grid_den * grid_den
    # n >= ceil(sqrt(target / q))
    n = math.isqrt(target // q)
    while n * n * q < target:
        n += 1
    u = Fraction(n, grid_den)
    # Exact certification against the original val
    while True:
        u2 = u * u
        if isinstance(val, QSqrt3):
            if val <= QSqrt3(u2):
                return u
        else:
            if val <= u2:
                return u
        n += 1
        u = Fraction(n, grid_den)


# ============================================================================
# 2. Exact Matrix Operations & Positive (Semi-)Definiteness Tests
# ============================================================================

def bareiss_pd_rational(mat):
    """
    Exact Sylvester criterion via fraction-free integer Bareiss elimination.
    Proves a symmetric rational matrix M is strictly positive definite (M > 0)
    iff all leading principal minors of D*M (D = lcm of denominators > 0) are > 0.
    """
    n = len(mat)
    # Check exact symmetry and compute common positive denominator D
    D = 1
    for i in range(n):
        for j in range(i, n):
            v = mat[i][j]
            if v != mat[j][i]:
                return False, f"Not symmetric at ({i},{j})"
            d = v.denominator
            if d != 1:
                D = math.lcm(D, d)

    # Build scaled exact integer matrix A = D * M
    A = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            v = mat[i][j]
            A[i][j] = v.numerator * (D // v.denominator)

    prev_pivot = 1
    for k in range(n):
        piv = A[k][k]
        if piv <= 0:
            return False, f"Non-positive leading minor at step {k}: {piv}"
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(i, n):
                num = piv * A[i][j] - aik * A[k][j]
                q, r = divmod(num, prev_pivot)
                if r != 0:
                    raise AssertionError(
                        f"Bareiss exact divisibility violated at k={k}, ({i},{j})"
                    )
                A[i][j] = q
                A[j][i] = q
        prev_pivot = piv
    return True, None


def ldlt_psd_qsqrt3(mat):
    """
    Exact symmetric LDL^T with diagonal pivoting over Q(sqrt(3)).
    Proves M >= 0 and returns exact (is_psd, rank, kernel_dim, pivots).
    """
    n = len(mat)
    M = [row[:] for row in mat]
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return False, 0, n, "Matrix not symmetric"

    pivots = []
    for k in range(n):
        # Verify no negative diagonal entry remains
        best_p = None
        best_score = None
        for p in range(k, n):
            s = M[p][p].sign()
            if s < 0:
                return False, len(pivots), n - len(pivots), f"Negative pivot at index {p}"
            if s > 0:
                # Prefer simpler rational/Q(sqrt(3)) pivot to keep fractions compact
                score = M[p][p].a.denominator.bit_length() + M[p][p].b.denominator.bit_length()
                if best_p is None or score < best_score:
                    best_p = p
                    best_score = score

        if best_p is None:
            # All remaining diagonals are 0; PSD iff all remaining off-diagonals are 0
            for i in range(k, n):
                for j in range(i + 1, n):
                    if not M[i][j].is_zero():
                        return False, len(pivots), n - len(pivots), (
                            f"Nonzero off-diagonal ({i},{j}) with zero diagonal"
                        )
            rank = len(pivots)
            return True, rank, n - rank, pivots

        # Symmetric swap of k and best_p
        if best_p != k:
            M[k], M[best_p] = M[best_p], M[k]
            for row in M:
                row[k], row[best_p] = row[best_p], row[k]

        dk = M[k][k]
        pivots.append(dk)
        inv_dk = dk.inv()
        for i in range(k + 1, n):
            mik = M[i][k]
            if mik.is_zero():
                continue
            scale = mik * inv_dk
            for j in range(i, n):
                mkj = M[k][j]
                if not mkj.is_zero():
                    val = M[i][j] - scale * mkj
                    M[i][j] = val
                    M[j][i] = val

    return True, n, 0, pivots


def certify_min_eig_qsqrt3(mat, lower_bound: Fraction, grid_den: int = 10**9):
    """
    Certify lambda_min(M) > lower_bound for a symmetric Q(sqrt(3)) matrix M:
    1. Round M entrywise to rational symmetric matrix R on grid 1/grid_den.
    2. Compute exact Q(sqrt(3)) squared Frobenius norm of E = M - R.
    3. Certify rational eta >= ||E||_F >= ||E||_op in exact Q(sqrt(3)).
    4. Run exact rational Bareiss PD test on R - (lower_bound + eta) * I.
    If passed, M = R + E >= (R - eta I) > lower_bound * I.
    """
    n = len(mat)
    R = [[Fraction(0)] * n for _ in range(n)]
    err_frob_sq = Q0
    max_entry_err = Q0

    for i in range(n):
        for j in range(i, n):
            mij = mat[i][j]
            if mij != mat[j][i]:
                return False, None, f"Not symmetric at ({i},{j})"
            rij = cert_round_qsqrt3(mij, grid_den)
            R[i][j] = rij
            R[j][i] = rij
            diff = mij - QSqrt3(rij)
            diff_sq = diff * diff
            if i == j:
                err_frob_sq = err_frob_sq + diff_sq
            else:
                err_frob_sq = err_frob_sq + diff_sq * 2
            abs_diff = diff if diff.sign() >= 0 else -diff
            if abs_diff > max_entry_err:
                max_entry_err = abs_diff

    eta = cert_sqrt_upper(err_frob_sq, grid_den=10**9)
    shift = lower_bound + eta
    shifted = [row[:] for row in R]
    for i in range(n):
        shifted[i][i] -= shift

    ok, msg = bareiss_pd_rational(shifted)
    return ok, eta, msg


def matmul_q3(A, B):
    n, m, k = len(A), len(B[0]), len(B)
    out = [[Q0] * m for _ in range(n)]
    for i in range(n):
        row_out = out[i]
        row_a = A[i]
        for r in range(k):
            air = row_a[r]
            if air.is_zero():
                continue
            row_b = B[r]
            for j in range(m):
                brj = row_b[j]
                if not brj.is_zero():
                    row_out[j] = row_out[j] + air * brj
    return out


def matmul_q3_rat(A, B_rat):
    """Multiply Q(sqrt(3)) matrix A by rational matrix B_rat."""
    n, m, k = len(A), len(B_rat[0]), len(B_rat)
    out = [[Q0] * m for _ in range(n)]
    for i in range(n):
        row_out = out[i]
        row_a = A[i]
        for r in range(k):
            air = row_a[r]
            if air.is_zero():
                continue
            row_b = B_rat[r]
            for j in range(m):
                brj = row_b[j]
                if brj != 0:
                    row_out[j] = row_out[j] + air * brj
    return out


def transpose(M):
    return [[M[r][c] for r in range(len(M))] for c in range(len(M[0]))]


# ============================================================================
# 3. Problem Mathematical Model: Objective C, Dual Slack Z(y), f_y(mu)
# ============================================================================

# CGLMP classes: (x, y, g_xy, l_xy) from paper/main.tex eq:I3
CLASSES = ((0, 0, 0, 2), (1, 0, 2, 0), (1, 1, 0, 2), (0, 1, 0, 1))
OFFDIAG_PAIRS = tuple(combinations(range(1, 13), 2))
assert len(OFFDIAG_PAIRS) == 66

# Equality constraint vectors t_1 = chi_B0 - e_0, t_2 = chi_B1 - e_0, t_3 = chi_A0 - chi_A1
T_VECS = (
    (-1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0),
    (-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1),
    ( 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 0, 0, 0),
)

# Four orthogonal tangent vectors in R^6 for local parameterization mu(delta)
TANGENT_VECS = (
    (1, -1,  0,  0,  0,  0),
    (1,  1, -2,  0,  0,  0),
    (0,  0,  0,  1, -1,  0),
    (0,  0,  0,  1,  1, -2),
)


def build_objective_C():
    """Symmetric 13x13 rational objective matrix C such that Tr(C X) = I_3."""
    C = [[Fraction(0)] * 13 for _ in range(13)]
    half = Fraction(1, 2)
    for x, y, g, l in CLASSES:
        for a in range(3):
            ia = 1 + 3 * x + a
            ibg = 7 + 3 * y + ((a - g) % 3)
            ibl = 7 + 3 * y + ((a - l) % 3)
            C[ia][ibg] += half
            C[ibg][ia] += half
            C[ia][ibl] -= half
            C[ibl][ia] -= half
    return C


C_OBJ = build_objective_C()


def dual_linear_part_rat(y):
    """Exact 13x13 rational matrix A(y) (without -C)."""
    half = Fraction(1, 2)
    M = [[Fraction(0)] * 13 for _ in range(13)]
    M[0][0] = y[0]
    for i in range(1, 7):
        val = y[i] * half
        M[i][0] = val
        M[0][i] = val
        M[i][i] = y[6 + i]
    for idx, (i, j) in enumerate(OFFDIAG_PAIRS):
        val = y[13 + idx] * half
        M[i][j] -= val
        M[j][i] -= val
    for block, t in enumerate(T_VECS):
        base = 79 + 13 * block
        for i in range(13):
            wi = y[base + i]
            ti = t[i]
            for j in range(i, 13):
                wj = y[base + j]
                tj = t[j]
                if (wi != 0 and tj != 0) or (ti != 0 and wj != 0):
                    val = (wi * tj + ti * wj) * half
                    M[i][j] -= val
                    if i != j:
                        M[j][i] -= val
    return M


def dual_slack_rat(y):
    """Exact 13x13 rational dual slack matrix Z(y) = A(y) - C."""
    M = dual_linear_part_rat(y)
    for i in range(13):
        for j in range(13):
            if C_OBJ[i][j] != 0:
                M[i][j] -= C_OBJ[i][j]
    return M


def dual_linear_part_q3(y):
    """Exact 13x13 Q(sqrt(3)) matrix A(y) (without -C)."""
    half = Fraction(1, 2)
    M = [[Q0] * 13 for _ in range(13)]
    M[0][0] = y[0]
    for i in range(1, 7):
        val = y[i] * half
        M[i][0] = val
        M[0][i] = val
        M[i][i] = y[6 + i]
    for idx, (i, j) in enumerate(OFFDIAG_PAIRS):
        val = y[13 + idx] * half
        M[i][j] = M[i][j] - val
        M[j][i] = M[j][i] - val
    for block, t in enumerate(T_VECS):
        base = 79 + 13 * block
        for i in range(13):
            wi = y[base + i]
            ti = t[i]
            for j in range(i, 13):
                wj = y[base + j]
                tj = t[j]
                term = Q0
                if not wi.is_zero() and tj != 0:
                    term = term + wi * tj
                if ti != 0 and not wj.is_zero():
                    term = term + wj * ti
                if not term.is_zero():
                    val = term * half
                    M[i][j] = M[i][j] - val
                    if i != j:
                        M[j][i] = M[j][i] - val
    return M


def dual_slack_q3(y):
    """Exact 13x13 Q(sqrt(3)) dual slack matrix Z(y) = A(y) - C."""
    M = dual_linear_part_q3(y)
    for i in range(13):
        for j in range(13):
            if C_OBJ[i][j] != 0:
                M[i][j] = M[i][j] - QSqrt3(C_OBJ[i][j])
    return M


def eval_fy_rat(y, mu):
    """Exact rational evaluation of f_y(mu) = y0 + sum_i y_i mu_i + 3 sum_i z_i mu_i^2."""
    total = y[0]
    for i in range(6):
        m = mu[i]
        total += y[1 + i] * m + 3 * y[7 + i] * m * m
    return total


def eval_fy_q3(y, mu):
    """Exact Q(sqrt(3)) evaluation of f_y(mu)."""
    total = y[0]
    for i in range(6):
        m = mu[i]
        total = total + y[1 + i] * m + y[7 + i] * (3 * m * m)
    return total


def strict_lt_tstar_rat(val: Fraction) -> bool:
    """Exact rational test: val < 2 + 2/sqrt(3) iff val <= 2 or 3*(val - 2)^2 < 4."""
    if val <= 2:
        return True
    diff = val - 2
    return 3 * diff * diff < 4


# ============================================================================
# 4. CHECK 1: Dyadic Covering Tree & Inner Ball Containment
# ============================================================================

def check_1_covering(boxes_data):
    print("\n" + "=" * 76)
    print("CHECK 1: Dyadic 4^4 Covering Tree & Inner Ball Containment")
    print("=" * 76)

    outer_raw = boxes_data["outer"]
    inner_raw = boxes_data["inner"]
    assert len(outer_raw) == 858, f"Expected 858 outer boxes, got {len(outer_raw)}"
    assert len(inner_raw) == 16, f"Expected 16 inner boxes, got {len(inner_raw)}"

    outer_boxes = []
    inner_boxes = []
    box_set = set()

    for idx, entry in enumerate(outer_raw):
        lo = tuple(Fraction(s) for s in entry[0])
        hi = tuple(Fraction(s) for s in entry[1])
        assert len(lo) == 4 and len(hi) == 4
        for k in range(4):
            assert 0 <= lo[k] < hi[k] <= 1, f"Invalid outer box {idx} axis {k}"
        key = (lo, hi)
        assert key not in box_set, f"Duplicate outer box {idx}"
        box_set.add(key)
        outer_boxes.append(key)

    for idx, entry in enumerate(inner_raw):
        lo = tuple(Fraction(s) for s in entry[0])
        hi = tuple(Fraction(s) for s in entry[1])
        assert len(lo) == 4 and len(hi) == 4
        for k in range(4):
            assert 0 <= lo[k] < hi[k] <= 1, f"Invalid inner box {idx} axis {k}"
        key = (lo, hi)
        assert key not in box_set, f"Duplicate/overlapping inner box {idx}"
        box_set.add(key)
        inner_boxes.append(key)

    assert len(box_set) == 874

    # Reconstruct exact subdivision from 4^4 dyadic grid, splitting first longest edge
    visited = set()
    discarded_unphysical = 0
    max_depth_seen = 0

    def walk_cover(lo, hi, depth=0):
        nonlocal discarded_unphysical, max_depth_seen
        if depth > max_depth_seen:
            max_depth_seen = depth
        if depth > 40:
            raise AssertionError(f"Covering recursion exceeded depth 40 at {(lo, hi)}")
        key = (lo, hi)
        if key in box_set:
            assert key not in visited, f"Box visited twice: {key}"
            visited.add(key)
            return
        # No interior point in P = {p_0+p_1 <= 1, p_2+p_3 <= 1} iff lo0+lo1 >= 1 or lo2+lo3 >= 1
        if lo[0] + lo[1] >= 1 or lo[2] + lo[3] >= 1:
            discarded_unphysical += 1
            return
        # Split the first longest edge at its midpoint
        k = max(range(4), key=lambda i: hi[i] - lo[i])
        mid = (lo[k] + hi[k]) / 2
        hi_left = list(hi)
        hi_left[k] = mid
        lo_right = list(lo)
        lo_right[k] = mid
        walk_cover(lo, tuple(hi_left), depth + 1)
        walk_cover(tuple(lo_right), hi, depth + 1)

    grid_roots_checked = 0
    for i0, i1, i2, i3 in product(range(4), repeat=4):
        lo = (Fraction(i0, 4), Fraction(i1, 4), Fraction(i2, 4), Fraction(i3, 4))
        hi = (Fraction(i0 + 1, 4), Fraction(i1 + 1, 4), Fraction(i2 + 1, 4), Fraction(i3 + 1, 4))
        grid_roots_checked += 1
        walk_cover(lo, hi, 0)

    assert grid_roots_checked == 256
    assert visited == box_set, (
        f"Covering mismatch: visited={len(visited)}, expected={len(box_set)}"
    )

    # Verify all 16 inner boxes lie inside ||mu - mu_bar||^2 <= (1/125)^2
    center = Fraction(1, 3)
    rad_sq_limit = Fraction(1, 125) ** 2  # 1/15625
    max_inner_dist_sq = Fraction(0)
    inner_vertices_checked = 0

    for idx, (lo, hi) in enumerate(inner_boxes):
        for a, b, c, d in product((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2]), (lo[3], hi[3])):
            mu = (a, b, 1 - a - b, c, d, 1 - c - d)
            dist_sq = sum((m - center) ** 2 for m in mu)
            assert dist_sq <= rad_sq_limit, (
                f"Inner box {idx} vertex {mu} has dist^2 = {dist_sq} > {rad_sq_limit}"
            )
            if dist_sq > max_inner_dist_sq:
                max_inner_dist_sq = dist_sq
            inner_vertices_checked += 1

    print(f"  [PASS] 4^4 dyadic roots traversed     : {grid_roots_checked}")
    print(f"  [PASS] Covered boxes (outer + inner)  : {len(outer_boxes)} + {len(inner_boxes)} = {len(visited)}")
    print(f"  [PASS] Exterior-to-int(P) pruned      : {discarded_unphysical} (max depth {max_depth_seen})")
    print(f"  [PASS] Inner vertices checked         : {inner_vertices_checked} (16 boxes x 16 corners)")
    print(f"  [PASS] Max ||mu - mu_bar||^2 (exact)  : {max_inner_dist_sq}")
    print(f"         Max ||mu - mu_bar|| (decimal)  : {math.sqrt(float(max_inner_dist_sq)):.12f} <= 0.008 = 1/125")
    return outer_boxes, inner_boxes, max_inner_dist_sq


# ============================================================================
# 5. CHECK 2: Outer Region Exact Rational Weak-NS Witnesses (858 boxes -> 937 leaves)
# ============================================================================

def physical_2d_vertices(a0: Fraction, a1: Fraction, b0: Fraction, b1: Fraction):
    """
    Exact extreme points of the 2D convex polytope:
      {(a, b) in [a0, a1] x [b0, b1] : a + b <= 1}.
    Returns a sorted list of distinct (a, b) Fraction pairs (empty if infeasible).
    """
    if a0 + b0 > 1:
        return []
    candidates = []
    # Rectangle corners satisfying a + b <= 1
    for a in (a0, a1):
        for b in (b0, b1):
            if a + b <= 1:
                candidates.append((a, b))
    # Intersections of a + b = 1 with the 4 box edges
    for a in (a0, a1):
        b = 1 - a
        if b0 <= b <= b1:
            candidates.append((a, b))
    for b in (b0, b1):
        a = 1 - b
        if a0 <= a <= a1:
            candidates.append((a, b))
    verts = sorted(set(candidates))
    # Sanity check: every vertex lies in [a0,a1]x[b0,b1] and a+b <= 1
    for a, b in verts:
        assert a0 <= a <= a1 and b0 <= b <= b1 and a + b <= 1
    return verts


def check_2_outer(outer_boxes, sol_dual):
    print("\n" + "=" * 76)
    print("CHECK 2: Outer Region Exact Weak-NS Certificates (858 boxes)")
    print("=" * 76)

    witnesses = sol_dual["outer"]["exact_witnesses"]
    assert len(witnesses) == 858, f"Expected 858 outer witnesses, got {len(witnesses)}"

    seen_indices = set()
    stats = {
        "leaves": 0,
        "splits": 0,
        "empty_nodes": 0,
        "full_box_leaves": 0,
        "clipped_leaves": 0,
        "vertices_evaluated": 0,
        "max_cap": None,
        "max_cap_box_idx": None,
        "min_sign_mult": None,
    }

    def verify_node(node, lo, hi, full_box, box_idx):
        if "split_axis" in node:
            stats["splits"] += 1
            k = node["split_axis"]
            assert k in (0, 1, 2, 3), f"Invalid split_axis {k} in box {box_idx}"
            mid = Fraction(node["midpoint"])
            assert lo[k] < mid < hi[k], (
                f"Invalid midpoint {mid} not strictly inside ({lo[k]}, {hi[k]}) in box {box_idx}"
            )
            hi_left = list(hi)
            hi_left[k] = mid
            lo_right = list(lo)
            lo_right[k] = mid
            verify_node(node["left"], lo, tuple(hi_left), False, box_idx)
            verify_node(node["right"], tuple(lo_right), hi, False, box_idx)
            return

        if node.get("empty_physical_intersection"):
            stats["empty_nodes"] += 1
            # Strictly empty intersection with closed Delta_3 x Delta_3
            assert lo[0] + lo[1] > 1 or lo[2] + lo[3] > 1, (
                f"Node claimed empty_physical_intersection but is non-empty: {(lo, hi)}"
            )
            return

        # Leaf node
        stats["leaves"] += 1
        raw_mult = node["rounded_exact"]["multipliers"]
        assert len(raw_mult) == 118, f"Expected 118 multipliers in box {box_idx}, got {len(raw_mult)}"
        y = [Fraction(s) for s in raw_mult]

        # 1) Weak NS constraint: y[106..111] == 0 (all 6 exact zeros)
        for k in range(106, 112):
            assert y[k] == 0, f"Weak NS violated at y[{k}] = {y[k]} in box {box_idx}"

        # 2) Sign constraints: y[7..78] >= 0
        for k in range(7, 79):
            assert y[k] >= 0, f"Sign constraint violated at y[{k}] = {y[k]} in box {box_idx}"
            if stats["min_sign_mult"] is None or y[k] < stats["min_sign_mult"]:
                stats["min_sign_mult"] = y[k]

        # 3) Exact rational Bareiss PD check on 13x13 Z(y) > 0
        Z = dual_slack_rat(y)
        ok, msg = bareiss_pd_rational(Z)
        assert ok, f"Z(y) not strictly PD in box {box_idx}: {msg}"

        # 4) Vertex evaluation of convex dual upper bound f_y(mu)
        if full_box:
            stats["full_box_leaves"] += 1
            verts_mu = [
                (a, b, 1 - a - b, c, d, 1 - c - d)
                for a, b, c, d in product(
                    (lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2]), (lo[3], hi[3])
                )
            ]
        else:
            stats["clipped_leaves"] += 1
            v0 = physical_2d_vertices(lo[0], hi[0], lo[1], hi[1])
            v1 = physical_2d_vertices(lo[2], hi[2], lo[3], hi[3])
            assert len(v0) > 0 and len(v1) > 0, (
                f"Leaf has empty physical intersection without empty flag in box {box_idx}: {(lo, hi)}"
            )
            verts_mu = []
            for a, b in v0:
                for c, d in v1:
                    mu = (a, b, 1 - a - b, c, d, 1 - c - d)
                    assert all(m >= 0 for m in mu)
                    verts_mu.append(mu)

        leaf_max = None
        for mu in verts_mu:
            val = eval_fy_rat(y, mu)
            stats["vertices_evaluated"] += 1
            assert strict_lt_tstar_rat(val), (
                f"Vertex bound not strictly < T* in box {box_idx}: val={val} ({float(val):.12f})"
            )
            if leaf_max is None or val > leaf_max:
                leaf_max = val

        if stats["max_cap"] is None or leaf_max > stats["max_cap"]:
            stats["max_cap"] = leaf_max
            stats["max_cap_box_idx"] = box_idx

    for entry in witnesses:
        idx = entry["index"]
        assert 0 <= idx < 858 and idx not in seen_indices, f"Bad witness index {idx}"
        seen_indices.add(idx)
        lo, hi = outer_boxes[idx]
        full_box = bool(entry["full_box"])
        verify_node(entry["tree"], lo, hi, full_box, idx)

    assert len(seen_indices) == 858
    assert stats["leaves"] == 937, f"Expected 937 leaves, got {stats['leaves']}"

    max_cap = stats["max_cap"]
    tstar_float = 2.0 + 2.0 / math.sqrt(3.0)
    gap = tstar_float - float(max_cap)

    print(f"  [PASS] Outer boxes verified           : {len(seen_indices)}")
    print(f"  [PASS] Tree splits / leaves / empty   : {stats['splits']} / {stats['leaves']} / {stats['empty_nodes']}")
    print(f"  [PASS] Full-box vs clipped leaves     : {stats['full_box_leaves']} / {stats['clipped_leaves']}")
    print(f"  [PASS] Total vertices evaluated       : {stats['vertices_evaluated']}")
    print(f"  [PASS] All leaves y[106..111] == 0    : True (6 x 937 = {6 * stats['leaves']} exact zeros)")
    print(f"  [PASS] All leaves y[7..78] >= 0       : True (min = {stats['min_sign_mult']} = {float(stats['min_sign_mult']):.3e})")
    print(f"  [PASS] All 937 Z(y) strictly PD       : True (exact Bareiss integer minors > 0)")
    print(f"  [PASS] Max leaf upper bound (exact)   : {max_cap}")
    print(f"         Max leaf upper bound (decimal) : {float(max_cap):.15f} (box #{stats['max_cap_box_idx']})")
    print(f"         T* = 2 + 2/sqrt(3)             : {tstar_float:.15f}")
    print(f"         Strict margin below T*         : {gap:.15e} (3*(cap-2)^2 < 4 certified)")
    return stats


# ============================================================================
# 6. CHECK 3: Exact Center Witness y_0 over Q(sqrt(3))
# ============================================================================

def check_3_center(sol_dual, sol_local):
    print("\n" + "=" * 76)
    print("CHECK 3: Center Exact Witness y_0 in Q(sqrt(3))")
    print("=" * 76)

    raw_y0 = sol_dual["exact_weak_y0"]["multipliers"]
    assert len(raw_y0) == 118
    y0 = [QSqrt3.from_pair(p) for p in raw_y0]

    # Verify consistency with sol_local["constant"]
    local_y0 = [QSqrt3.from_pair(p) for p in sol_local["constant"]]
    assert y0 == local_y0, "sol_dual exact_weak_y0 differs from sol_local constant!"

    # 1) Weak NS constraint: y0[106..111] == 0
    for k in range(106, 112):
        assert y0[k].is_zero(), f"y0[{k}] != 0: {y0[k]}"

    # 2) Sign constraints: y0[7..78] >= 0
    zero_signs = 0
    pos_signs = 0
    for k in range(7, 79):
        s = y0[k].sign()
        assert s >= 0, f"y0[{k}] < 0: {y0[k]}"
        if s == 0:
            zero_signs += 1
        else:
            pos_signs += 1

    # 3) Exact value at uniform point (1/3,...,1/3)
    mu_bar = (Fraction(1, 3),) * 6
    val = eval_fy_q3(y0, mu_bar)
    assert val == T_STAR, f"f_y0(mu_bar) = {val.fmt()}, expected {T_STAR.fmt()}"

    # 4) Exact Q(sqrt(3)) LDL^T on Z(y0): PSD with rank=8, kernel=5
    Z0 = dual_slack_q3(y0)
    is_psd, rank, kdim, pivots = ldlt_psd_qsqrt3(Z0)
    assert is_psd, f"Z(y0) is not PSD: {pivots}"
    assert rank == 8 and kdim == 5, f"Expected rank=8, kernel=5; got rank={rank}, kernel={kdim}"

    print(f"  [PASS] sol_dual y0 == sol_local y0    : True (118 Q(sqrt(3)) multipliers)")
    print(f"  [PASS] Weak NS y0[106..111] == 0      : True")
    print(f"  [PASS] Sign y0[7..78] >= 0            : True ({zero_signs} zero, {pos_signs} strictly positive)")
    print(f"  [PASS] f_y0(1/3,...,1/3) exact        : {val.fmt()} == T*")
    print(f"  [PASS] Z(y0) >= 0 exact LDL^T         : True (rank = {rank}, kernel_dim = {kdim})")
    return y0, Z0


# ============================================================================
# 7. CHECK 4: Local Quadratic Certificate (local.json, |delta| <= R = 1/125)
# ============================================================================

def check_4_local(sol_local, inner_boxes):
    print("\n" + "=" * 76)
    print("CHECK 4: Local Quadratic Certificate (|delta| <= R = 1/125)")
    print("=" * 76)

    R = Fraction(1, 125)

    # Parse raw arrays
    G = [[QSqrt3.from_pair(p) for p in row] for row in sol_local["basis"]]
    assert len(G) == 13 and all(len(row) == 13 for row in G)
    y0 = [QSqrt3.from_pair(p) for p in sol_local["constant"]]
    assert len(y0) == 118
    Y1 = [[QSqrt3.from_pair(p) for p in row] for row in sol_local["linear"]]
    assert len(Y1) == 4 and all(len(row) == 118 for row in Y1)
    Y2_raw = [[Fraction(s) for s in row] for row in sol_local["quadratic"]]
    quad_pairs = list(combinations_with_replacement(range(4), 2))
    assert len(Y2_raw) == 10 and all(len(row) == 118 for row in Y2_raw)

    # Map symmetric (i, j) -> Y2[i][j] (exact symmetric tensor: y(d) = y0 + Y1 d + sum_{i,j} d_i d_j Y2_{ij})
    Y2 = [[None] * 4 for _ in range(4)]
    for idx, (i, j) in enumerate(quad_pairs):
        Y2[i][j] = Y2_raw[idx]
        Y2[j][i] = Y2_raw[idx]

    # 4.1 Weak NS exact zero across y0, Y1, Y2
    for k in range(106, 112):
        assert y0[k].is_zero(), f"y0[{k}] != 0"
        for i in range(4):
            assert Y1[i][k].is_zero(), f"Y1[{i}][{k}] != 0"
        for idx in range(10):
            assert Y2_raw[idx][k] == 0, f"Y2[{idx}][{k}] != 0"
    print("  [PASS] 4.1 Weak NS [106..111] == 0    : True across y0, Y1 (4x6), Y2 (10x6)")

    # 4.2 Invertibility of G: certify G^T G >= (1/2) I
    Gt = transpose(G)
    GtG = matmul_q3(Gt, G)
    ok_G, eta_G, msg_G = certify_min_eig_qsqrt3(GtG, Fraction(1, 2), grid_den=10**9)
    assert ok_G, f"G^T G >= (1/2) I failed: {msg_G}"
    print(f"  [PASS] 4.2 G^T G > (1/2) I            : True (rounding Frobenius error <= {float(eta_G):.3e})")

    # 4.3 Exact transformed blocks hat_Z = G^T Z G and kernel vanishing
    Z0 = dual_slack_q3(y0)
    Z0_hat = matmul_q3(matmul_q3(Gt, Z0), G)
    for r in range(13):
        for c in range(13):
            if r >= 8 or c >= 8:
                assert Z0_hat[r][c].is_zero(), f"Z0_hat[{r}][{c}] != 0"

    Z1_hat = []
    for i in range(4):
        Z1i = dual_linear_part_q3(Y1[i])
        Z1i_hat = matmul_q3(matmul_q3(Gt, Z1i), G)
        for r in range(8, 13):
            for c in range(8, 13):
                assert Z1i_hat[r][c].is_zero(), f"Z1_hat[{i}][{r}][{c}] != 0"
        Z1_hat.append(Z1i_hat)

    # Compute Z2_hat[i][j] for symmetric pairs (10 unique, fill 4x4)
    Z2_hat = [[None] * 4 for _ in range(4)]
    for i, j in quad_pairs:
        Z2ij_rat = dual_linear_part_rat(Y2[i][j])
        # Gt * Z2ij_rat * G
        tmp = matmul_q3_rat(Gt, Z2ij_rat)
        Z2ij_hat = matmul_q3(tmp, G)
        Z2_hat[i][j] = Z2ij_hat
        Z2_hat[j][i] = Z2ij_hat

    print("  [PASS] 4.3 Kernel block vanishing     : Z0_hat[8..12,*]=0, Z1_hat_i[8..12,8..12]=0 (exact)")

    # 4.4 Scaled congruence 28x28 block matrix M28 >= m0 I and remainder bounds
    M28 = [[Q0] * 28 for _ in range(28)]
    # Top-left 8x8: Z_{0p}
    for r in range(8):
        for c in range(8):
            M28[r][c] = Z0_hat[r][c]
    # Top-right 8x20 & bottom-left 20x8: W_tilde = [Z1_hat_i,pk]_i
    for i in range(4):
        for r in range(8):
            for c in range(5):
                val = Z1_hat[i][r][8 + c]
                M28[r][8 + 5 * i + c] = val
                M28[8 + 5 * i + c][r] = val
    # Bottom-right 20x20: K_tilde = [Z2_hat_{ij,kk}]_{ij}
    for i in range(4):
        for j in range(4):
            for r in range(5):
                for c in range(5):
                    M28[8 + 5 * i + r][8 + 5 * j + c] = Z2_hat[i][j][8 + r][8 + c]

    m0 = Fraction(29, 200)  # 0.145
    ok_M28, eta_M28, msg_M28 = certify_min_eig_qsqrt3(M28, m0, grid_den=10**9)
    assert ok_M28, f"M28 >= {m0} I failed: {msg_M28}"

    # Exact Frobenius tensor upper bounds e_1, e_2, b_2:
    # For |d|=1:
    # ||sum_i d_i Z1_{i,pp}||_op <= sqrt(sum_i ||Z1_{i,pp}||_F^2)
    # ||sum_{i,j} d_i d_j Z2_{ij,pp}||_op <= sqrt(sum_{i,j} ||Z2_{ij,pp}||_F^2)
    # ||sum_{i,j} d_i d_j Z2_{ij,pk}||_op <= sqrt(sum_{i,j} ||Z2_{ij,pk}||_F^2)
    s_e1 = Q0
    for i in range(4):
        for r in range(8):
            for c in range(8):
                v = Z1_hat[i][r][c]
                s_e1 = s_e1 + v * v

    s_e2 = Q0
    s_b2 = Q0
    for i in range(4):
        for j in range(4):
            mat_ij = Z2_hat[i][j]
            for r in range(8):
                for c in range(8):
                    v = mat_ij[r][c]
                    s_e2 = s_e2 + v * v
                for c in range(5):
                    v = mat_ij[r][8 + c]
                    s_b2 = s_b2 + v * v

    e1 = cert_sqrt_upper(s_e1, grid_den=10**6)
    e2 = cert_sqrt_upper(s_e2, grid_den=10**6)
    b2 = cert_sqrt_upper(s_b2, grid_den=10**6)

    slack_rem = R * (e1 + b2) + R * R * e2
    assert slack_rem < m0, f"Slack remainder {slack_rem} >= m0={m0}"
    print(f"  [PASS] 4.4 M28 > m0*I (m0={m0})     : True (err <= {float(eta_M28):.3e})")
    print(f"         e1 <= {e1} ({float(e1):.6f})")
    print(f"         e2 <= {e2} ({float(e2):.6f})")
    print(f"         b2 <= {b2} ({float(b2):.6f})")
    print(f"         R*(e1+b2) + R^2*e2 = {float(slack_rem):.8f} < {float(m0):.8f} (margin {float(m0 - slack_rem):.8f})")

    # 4.5 Dual objective polynomial f(delta) = f_{y(delta)}(mu(delta))
    # Represent polynomial in 4 variables as dict {(a0,a1,a2,a3): QSqrt3}
    def poly_add(p, exp, coeff):
        if coeff.is_zero():
            return
        cur = p.get(exp)
        if cur is None:
            p[exp] = coeff
        else:
            nv = cur + coeff
            if nv.is_zero():
                del p[exp]
            else:
                p[exp] = nv

    def poly_mul(p1, p2):
        out = {}
        for e1_t, c1 in p1.items():
            for e2_t, c2 in p2.items():
                e = (e1_t[0] + e2_t[0], e1_t[1] + e2_t[1], e1_t[2] + e2_t[2], e1_t[3] + e2_t[3])
                poly_add(out, e, c1 * c2)
        return out

    def y_component_poly(k):
        p = {}
        poly_add(p, (0, 0, 0, 0), y0[k])
        for i in range(4):
            e = [0, 0, 0, 0]
            e[i] = 1
            poly_add(p, tuple(e), Y1[i][k])
        for i in range(4):
            for j in range(4):
                v = Y2[i][j][k]
                if v != 0:
                    e = [0, 0, 0, 0]
                    e[i] += 1
                    e[j] += 1
                    poly_add(p, tuple(e), QSqrt3(v))
        return p

    # Build mu_m(delta) for m = 0..5
    mu_polys = []
    for m in range(6):
        pm = {(0, 0, 0, 0): QSqrt3(Fraction(1, 3))}
        for i in range(4):
            t_im = TANGENT_VECS[i][m]
            if t_im != 0:
                e = [0, 0, 0, 0]
                e[i] = 1
                poly_add(pm, tuple(e), QSqrt3(t_im))
        mu_polys.append(pm)

    f_poly = y_component_poly(0)
    for m in range(6):
        ym_lin = y_component_poly(1 + m)
        zm_quad = y_component_poly(7 + m)
        term1 = poly_mul(ym_lin, mu_polys[m])
        mu_sq = poly_mul(mu_polys[m], mu_polys[m])
        # Multiply mu_sq by 3
        mu_sq_3 = {e: c * 3 for e, c in mu_sq.items()}
        term2 = poly_mul(zm_quad, mu_sq_3)
        for e, c in term1.items():
            poly_add(f_poly, e, c)
        for e, c in term2.items():
            poly_add(f_poly, e, c)

    # Cross-check exact polynomial identity at a concrete test point delta_test
    d_test = (Fraction(1, 200), Fraction(-1, 300), Fraction(1, 500), Fraction(1, 700))
    y_test = []
    for k in range(118):
        yk = y0[k]
        for i in range(4):
            yk = yk + Y1[i][k] * d_test[i]
        for i in range(4):
            for j in range(4):
                v = Y2[i][j][k]
                if v != 0:
                    yk = yk + QSqrt3(v * d_test[i] * d_test[j])
        y_test.append(yk)
    mu_test = tuple(
        Fraction(1, 3) + sum(d_test[i] * TANGENT_VECS[i][m] for i in range(4))
        for m in range(6)
    )
    direct_val = eval_fy_q3(y_test, mu_test)
    poly_val = Q0
    for e, c in f_poly.items():
        mon = (d_test[0] ** e[0]) * (d_test[1] ** e[1]) * (d_test[2] ** e[2]) * (d_test[3] ** e[3])
        poly_val = poly_val + c * mon
    assert direct_val == poly_val, "f_poly cross-check failed!"

    # Check degree <= 4
    for e in f_poly:
        assert sum(e) <= 4, f"Unexpected monomial degree > 4: {e}"

    # Constant term == T*
    f0 = f_poly.get((0, 0, 0, 0), Q0)
    assert f0 == T_STAR, f"f(0) = {f0.fmt()}, expected T*"

    # Linear terms == 0
    for i in range(4):
        e = [0, 0, 0, 0]
        e[i] = 1
        lin_c = f_poly.get(tuple(e), Q0)
        assert lin_c.is_zero(), f"Nonzero linear term in f(delta) at axis {i}: {lin_c}"

    # Quadratic symmetric 4x4 matrix Q (so degree-2 part = delta^T Q delta)
    neg_Q = [[Q0] * 4 for _ in range(4)]
    for i in range(4):
        e = [0, 0, 0, 0]
        e[i] = 2
        neg_Q[i][i] = -f_poly.get(tuple(e), Q0)
        for j in range(i + 1, 4):
            e2 = [0, 0, 0, 0]
            e2[i] = 1
            e2[j] = 1
            val = -f_poly.get(tuple(e2), Q0) * Fraction(1, 2)
            neg_Q[i][j] = val
            neg_Q[j][i] = val

    c0 = Fraction(59, 200)  # 0.295
    ok_Q, eta_Q, msg_Q = certify_min_eig_qsqrt3(neg_Q, c0, grid_den=10**9)
    assert ok_Q, f"-Q >= {c0} I failed: {msg_Q}"

    # Exact symmetrized tensor Frobenius bounds for cubic (r3) and quartic (r4) terms:
    # For homogeneous degree d: sum_{|alpha|=d} c_alpha^2 / m(alpha), where m(alpha) = d! / prod(alpha_i!)
    s_r3 = Q0
    s_r4 = Q0
    for e, c in f_poly.items():
        deg = sum(e)
        if deg == 3:
            mult = math.factorial(3) // (
                math.factorial(e[0]) * math.factorial(e[1]) * math.factorial(e[2]) * math.factorial(e[3])
            )
            s_r3 = s_r3 + (c * c) * Fraction(1, mult)
        elif deg == 4:
            mult = math.factorial(4) // (
                math.factorial(e[0]) * math.factorial(e[1]) * math.factorial(e[2]) * math.factorial(e[3])
            )
            s_r4 = s_r4 + (c * c) * Fraction(1, mult)

    r3 = cert_sqrt_upper(s_r3, grid_den=10**6)
    r4 = cert_sqrt_upper(s_r4, grid_den=10**6)
    obj_rem = R * r3 + R * R * r4
    assert obj_rem < c0, f"Objective remainder {obj_rem} >= c0={c0}"

    print(f"  [PASS] 4.5 f(0) == T*, grad f(0) == 0 : True (exact, test-point cross-checked)")
    print(f"         -Q > c0*I (c0={c0})        : True (err <= {float(eta_Q):.3e})")
    print(f"         r3 <= {r3} ({float(r3):.6f})")
    print(f"         r4 <= {r4} ({float(r4):.6f})")
    print(f"         R*r3 + R^2*r4 = {float(obj_rem):.8f} < {float(c0):.8f} (margin {float(c0 - obj_rem):.8f})")

    # 4.6 Sign constraints y[7..78](delta) >= 0 on |delta| <= R
    zero_count = 0
    pos_count = 0
    min_pos_margin = None
    min_pos_idx = None

    for k in range(7, 79):
        ak = y0[k]
        # Build 4x4 symmetric rational matrix H_k
        Hk = [[Y2[i][j][k] for j in range(4)] for i in range(4)]
        sgn = ak.sign()
        assert sgn >= 0, f"y0[{k}] < 0"
        if sgn == 0:
            zero_count += 1
            for i in range(4):
                assert Y1[i][k].is_zero(), f"y0[{k}]==0 but Y1[{i}][{k}] != 0"
            ok_H, msg_H = bareiss_pd_rational(Hk)
            assert ok_H, f"y0[{k}]==0 but H_k not strictly PD: {msg_H}"
        else:
            pos_count += 1
            s_v = Q0
            for i in range(4):
                bki = Y1[i][k]
                s_v = s_v + bki * bki
            vk = cert_sqrt_upper(s_v, grid_den=10**6)
            s_w = Fraction(0)
            for i in range(4):
                for j in range(4):
                    s_w += Hk[i][j] * Hk[i][j]
            wk = cert_sqrt_upper(s_w, grid_den=10**6)
            lb = ak - QSqrt3(R * vk + R * R * wk)
            assert lb.sign() > 0, (
                f"Positive sign multiplier k={k} fails lower bound: ak={ak.to_float()}, "
                f"R*vk + R^2*wk = {float(R*vk + R*R*wk)}"
            )
            if min_pos_margin is None or lb < min_pos_margin:
                min_pos_margin = lb
                min_pos_idx = k

    print(f"  [PASS] 4.6 Sign y[7..78](delta) >= 0  : {zero_count} zero-center (grad=0, H_k > 0), {pos_count} pos-center")
    print(f"         Min positive margin on |d|<=R  : {min_pos_margin.to_float():.10e} (index k={min_pos_idx})")

    # 4.7 Tangent metric diag(2, 6, 2, 6) and inner box containment in |delta| < R
    G_tau = [
        [sum(TANGENT_VECS[i][m] * TANGENT_VECS[j][m] for m in range(6)) for j in range(4)]
        for i in range(4)
    ]
    expected_metric = [[2, 0, 0, 0], [0, 6, 0, 0], [0, 0, 2, 0], [0, 0, 0, 6]]
    assert G_tau == expected_metric, f"Tangent metric mismatch: {G_tau}"

    # Verify directly that all 16 inner boxes map into |delta|^2 <= (1/2)*R^2 < R^2
    # Since tau_i are orthogonal with norms^2 = (2,6,2,6), delta_i = (mu - mu_bar) . tau_i / ||tau_i||^2
    max_delta_sq = Fraction(0)
    center = Fraction(1, 3)
    for lo, hi in inner_boxes:
        for a, b, c, d in product((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2]), (lo[3], hi[3])):
            mu = (a, b, 1 - a - b, c, d, 1 - c - d)
            diff = tuple(m - center for m in mu)
            deltas = [
                sum(diff[m] * TANGENT_VECS[i][m] for m in range(6)) / G_tau[i][i]
                for i in range(4)
            ]
            # Verify exact reconstruction mu == mu_bar + sum delta_i tau_i
            for m in range(6):
                recon = center + sum(deltas[i] * TANGENT_VECS[i][m] for i in range(4))
                assert recon == mu[m]
            d_sq = sum(di * di for di in deltas)
            mu_sq = sum(x * x for x in diff)
            assert mu_sq >= 2 * d_sq
            assert d_sq * 2 <= R * R
            assert d_sq < R * R
            if d_sq > max_delta_sq:
                max_delta_sq = d_sq

    print(f"  [PASS] 4.7 Tangent metric G_tau       : diag(2, 6, 2, 6) => ||mu - mu_bar||^2 >= 2|delta|^2")
    print(f"         Max |delta|^2 on 16 inner boxes: {max_delta_sq} <= (1/2)*R^2 = {R*R/2}")
    print(f"         Max |delta| (decimal)          : {math.sqrt(float(max_delta_sq)):.12f} < 1/(125*sqrt(2)) < 0.008")

    return {
        "eta_G": eta_G,
        "m0": m0,
        "eta_M28": eta_M28,
        "e1": e1,
        "e2": e2,
        "b2": b2,
        "slack_rem": slack_rem,
        "c0": c0,
        "eta_Q": eta_Q,
        "r3": r3,
        "r4": r4,
        "obj_rem": obj_rem,
        "zero_signs": zero_count,
        "pos_signs": pos_count,
        "min_pos_margin": min_pos_margin,
        "min_pos_idx": min_pos_idx,
        "max_delta_sq": max_delta_sq,
    }


# ============================================================================
# 8. CHECK 5: Attainment (Section 2.5 Gupta-Pienaar 12 Vectors in Delta_9)
# ============================================================================

def check_5_attainment():
    print("\n" + "=" * 76)
    print("CHECK 5: Attainment — Section 2.5 Gupta-Pienaar 12 Vectors in Q(sqrt(3))")
    print("=" * 76)

    # omega = e^{2*pi*i/3} = -1/2 + i*(sqrt(3)/2)
    omega = CQSqrt3(QSqrt3(Fraction(-1, 2), 0), QSqrt3(0, Fraction(1, 2)))
    omega_pows = [
        CQSqrt3(Q1, Q0),             # omega^0 = 1
        omega,                       # omega^1
        omega * omega,               # omega^2
    ]
    # Sanity check: omega^3 == 1
    w3 = omega_pows[2] * omega
    assert w3.re == Q1 and w3.im == Q0

    # h = (1/4)[(1 + sqrt(3)) + i*(1 - sqrt(3))], k = (1/2)(-1 + i)
    h = CQSqrt3(
        QSqrt3(Fraction(1, 4), Fraction(1, 4)),
        QSqrt3(Fraction(1, 4), Fraction(-1, 4)),
    )
    h_bar = h.conj()
    k = CQSqrt3(QSqrt3(Fraction(-1, 2), 0), QSqrt3(Fraction(1, 2), 0))
    c0 = CQSqrt3(Q0, Q0)
    c1 = CQSqrt3(Q1, Q0)

    def f_w(w0, w1):
        """Return 9-vector in Q(sqrt(3))^9 indexed by (r, s) in Z_3^2."""
        vec = []
        ninth = Fraction(1, 9)
        for r in range(3):
            wr = w0 * omega_pows[r]
            for s in range(3):
                ws = w1 * omega_pows[s]
                re_sum = wr.re + ws.re
                vec.append((Q1 + re_sum) * ninth)
        return vec

    u = [[None] * 3 for _ in range(2)]
    v = [[None] * 3 for _ in range(2)]
    for a in range(3):
        rot = omega_pows[(-a) % 3]
        u[0][a] = f_w(rot * c1, rot * c0)
        u[1][a] = f_w(rot * c0, rot * c1)
    for b in range(3):
        rot = omega_pows[(-b) % 3]
        v[0][b] = f_w(rot * h, rot * k)
        v[1][b] = f_w(rot * h_bar, rot * h)

    all_12 = [u[0][a] for a in range(3)] + [u[1][a] for a in range(3)] + \
             [v[0][b] for b in range(3)] + [v[1][b] for b in range(3)]
    assert len(all_12) == 12

    # 1) Simplex Delta_9 check: all coordinates >= 0, sum == 1
    min_coord = None
    for idx, vec in enumerate(all_12):
        assert len(vec) == 9
        total = Q0
        for coord in vec:
            assert coord.sign() >= 0, f"Negative coordinate in vector {idx}: {coord}"
            if min_coord is None or coord < min_coord:
                min_coord = coord
            total = total + coord
        assert total == Q1, f"Vector {idx} sum != 1: {total}"

    # 2) Germ condition: 1/12 <= p . q <= 1/6 for all 144 ordered pairs
    lo_germ = QSqrt3(Fraction(1, 12))
    hi_germ = QSqrt3(Fraction(1, 6))
    min_dot = None
    max_dot = None
    for i in range(12):
        for j in range(12):
            dot = Q0
            for idx in range(9):
                dot = dot + all_12[i][idx] * all_12[j][idx]
            assert dot >= lo_germ and dot <= hi_germ, (
                f"Germ bound violated for pair ({i},{j}): {dot.fmt()}"
            )
            if min_dot is None or dot < min_dot:
                min_dot = dot
            if max_dot is None or dot > max_dot:
                max_dot = dot

    # 3) Bob normalization & Alice no-signalling with unbiased weights 1/3
    c_center = [QSqrt3(Fraction(1, 9))] * 9
    third = Fraction(1, 3)

    for y in range(2):
        bary_b = [Q0] * 9
        for b in range(3):
            for idx in range(9):
                bary_b[idx] = bary_b[idx] + v[y][b][idx] * third
        assert bary_b == c_center, f"Bob normalization failed for y={y}"

    bary_a = []
    for x in range(2):
        ba = [Q0] * 9
        for a in range(3):
            for idx in range(9):
                ba[idx] = ba[idx] + u[x][a][idx] * third
        assert ba == c_center, f"Alice prior != c for x={x}"
        bary_a.append(ba)
    assert bary_a[0] == bary_a[1], "Strong no-signalling failed!"

    # 4) Joint distribution p(a,b|x,y) = (1/9)*(36 * u^x_a . v^y_b - 3), marginals & I_3
    ninth = Fraction(1, 9)
    probs = {}
    for x in range(2):
        for y in range(2):
            tot = Q0
            for a in range(3):
                for b in range(3):
                    dot = Q0
                    for idx in range(9):
                        dot = dot + u[x][a][idx] * v[y][b][idx]
                    p_ab = (dot * 36 - QSqrt3(3)) * ninth
                    assert p_ab.sign() >= 0, f"Negative joint prob at ({a},{b}|{x},{y})"
                    probs[(x, y, a, b)] = p_ab
                    tot = tot + p_ab
            assert tot == Q1, f"Joint probs do not sum to 1 for ({x},{y})"

    # Operational (weak) no-signalling check on Bob's marginals and Alice's marginals
    for y in range(2):
        for b in range(3):
            mb0 = sum((probs[(0, y, a, b)] for a in range(3)), Q0)
            mb1 = sum((probs[(1, y, a, b)] for a in range(3)), Q0)
            assert mb0 == mb1 == QSqrt3(third), f"Bob marginal NS failed at y={y}, b={b}"
    for x in range(2):
        for a in range(3):
            ma0 = sum((probs[(x, 0, a, b)] for b in range(3)), Q0)
            ma1 = sum((probs[(x, 1, a, b)] for b in range(3)), Q0)
            assert ma0 == ma1 == QSqrt3(third), f"Alice marginal NS failed at x={x}, a={a}"

    # Evaluate I_3 from CLASSES
    I3 = Q0
    class_vals = []
    for x, y, g, l in CLASSES:
        qg = Q0
        ql = Q0
        for a in range(3):
            qg = qg + probs[(x, y, a, (a - g) % 3)]
            ql = ql + probs[(x, y, a, (a - l) % 3)]
        class_vals.append((x, y, qg, ql))
        I3 = I3 + (qg - ql)

    assert I3 == T_STAR, f"I3 = {I3.fmt()}, expected {T_STAR.fmt()}"

    print(f"  [PASS] 12 vectors in Delta_9          : True (all 108 coords >= 0, min = {min_coord.fmt()})")
    print(f"  [PASS] All 144 germ inner products    : True (min = {min_dot.fmt()}, max = {max_dot.fmt()})")
    print(f"  [PASS] Bob normalization sum_b v/3=c  : True (y=0, 1)")
    print(f"  [PASS] Strong & weak no-signalling    : True (all marginals == 1/3)")
    print(f"  [PASS] Exact CGLMP score I_3          : {I3.fmt()} == T* ({I3.to_float():.15f})")
    return {
        "min_coord": min_coord,
        "min_dot": min_dot,
        "max_dot": max_dot,
        "I3": I3,
    }


# ============================================================================
# Main Entrypoint
# ============================================================================

def main():
    t0 = time.perf_counter()
    here = Path(__file__).resolve().parent

    boxes_path = here.parent / "certificate" / "boxes.json"
    sol_dual_path = here / "outer.json"
    sol_local_path = here / "local.json"

    print("=" * 76)
    print("NEON INDEPENDENT EXACT-ARITHMETIC VERIFIER (WEAK NO-SIGNALLING CGLMP)")
    print("=" * 76)
    print(f"Python    : {sys.version.split()[0]} (stdlib only)")

    with open(boxes_path, "r", encoding="utf-8") as f:
        boxes_data = json.load(f)
    with open(sol_dual_path, "r", encoding="utf-8") as f:
        sol_dual = json.load(f)
    with open(sol_local_path, "r", encoding="utf-8") as f:
        sol_local = json.load(f)

    outer_boxes, inner_boxes, _ = check_1_covering(boxes_data)
    check_2_outer(outer_boxes, sol_dual)
    check_3_center(sol_dual, sol_local)
    check_4_local(sol_local, inner_boxes)
    check_5_attainment()

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 76)
    print(f"ALL 5 EXACT-ARITHMETIC CHECKS PASSED IN {elapsed:.3f} s.")
    print("THEOREM VERIFIED: Under weak no-signalling, I_3 <= 2 + 2/sqrt(3) with")
    print("strict inequality for all mu != (1/3,...,1/3) and exact attainment at mu_bar.")
    print("=" * 76)


if __name__ == "__main__":
    main()
