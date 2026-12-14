"""Exact high-precision validator for Kaggle Santa 2025 Christmas tree packings.

Uses 28-digit Decimal arithmetic directly on the official 15-vertex tree polygon
(completely independent of the C++ 4-part SAT collision engine).
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from pathlib import Path

import pandas as pd

getcontext().prec = 28

TREE_AREA = Decimal("0.245625")

# Official Kaggle Santa 2025 15-vertex polygon (unscaled)
BASE_VERTICES: list[tuple[Decimal, Decimal]] = [
    (Decimal("0.0"), Decimal("0.8")),
    (Decimal("0.125"), Decimal("0.5")),
    (Decimal("0.0625"), Decimal("0.5")),
    (Decimal("0.2"), Decimal("0.25")),
    (Decimal("0.1"), Decimal("0.25")),
    (Decimal("0.35"), Decimal("0.0")),
    (Decimal("0.075"), Decimal("0.0")),
    (Decimal("0.075"), Decimal("-0.2")),
    (Decimal("-0.075"), Decimal("-0.2")),
    (Decimal("-0.075"), Decimal("0.0")),
    (Decimal("-0.35"), Decimal("0.0")),
    (Decimal("-0.1"), Decimal("0.25")),
    (Decimal("-0.2"), Decimal("0.25")),
    (Decimal("-0.0625"), Decimal("0.5")),
    (Decimal("-0.125"), Decimal("0.5")),
]


def _dec_cos_sin(deg: Decimal) -> tuple[Decimal, Decimal]:
    # Convert angle in degrees to radians via high-precision Taylor series
    pi = Decimal("3.141592653589793238462643383")
    rad = (deg % Decimal("360")) * pi / Decimal("180")
    if rad > pi:
        rad -= Decimal("2") * pi
    x2 = rad * rad
    cos_v, sin_v = Decimal("1"), rad
    tc, ts = Decimal("1"), rad
    for k in range(1, 20):
        tc = -tc * x2 / Decimal((2 * k - 1) * (2 * k))
        ts = -ts * x2 / Decimal((2 * k) * (2 * k + 1))
        cos_v += tc
        sin_v += ts
    return cos_v, sin_v


def tree_polygon(x: float | str, y: float | str, deg: float | str) -> list[tuple[Decimal, Decimal]]:
    cx, cy, ang = Decimal(str(x)), Decimal(str(y)), Decimal(str(deg))
    c, s = _dec_cos_sin(ang)
    return [(cx + vx * c - vy * s, cy + vx * s + vy * c) for vx, vy in BASE_VERTICES]


def _bbox(poly: list[tuple[Decimal, Decimal]]) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), max(xs), min(ys), max(ys)


def _cross(ax: Decimal, ay: Decimal, bx: Decimal, by: Decimal) -> Decimal:
    return ax * by - ay * bx


def _orient(a, b, c) -> Decimal:
    return _cross(b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1])


def _point_on_segment(p, a, b, eps: Decimal) -> bool:
    if abs(_orient(a, b, p)) > eps:
        return False
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def _point_strictly_inside(p, poly, eps: Decimal) -> bool:
    """Ray-casting strictly-inside check (returns False if point lies on boundary)."""
    n = len(poly)
    for i in range(n):
        if _point_on_segment(p, poly[i], poly[(i + 1) % n], eps):
            return False
    inside = False
    px, py = p
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_int:
                inside = not inside
    return inside


def _segments_strictly_cross(a, b, c, d, eps: Decimal) -> bool:
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    return ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    )


def polygons_overlap(p1, p2, eps: Decimal = Decimal("1e-18")) -> bool:
    """True iff interiors of simple polygons p1 and p2 intersect (boundary touching allowed)."""
    b1, b2 = _bbox(p1), _bbox(p2)
    if b1[1] <= b2[0] or b2[1] <= b1[0] or b1[3] <= b2[2] or b2[3] <= b1[2]:
        return False

    n1, n2 = len(p1), len(p2)
    # 1. Any strict edge-edge crossing implies interior overlap
    for i in range(n1):
        a, b = p1[i], p1[(i + 1) % n1]
        for j in range(n2):
            if _segments_strictly_cross(a, b, p2[j], p2[(j + 1) % n2], eps):
                return True

    # 2. Any vertex or edge midpoint strictly inside the other polygon
    for v in p1:
        if _point_strictly_inside(v, p2, eps):
            return True
    for v in p2:
        if _point_strictly_inside(v, p1, eps):
            return True
    for i in range(n1):
        m = ((p1[i][0] + p1[(i + 1) % n1][0]) / 2, (p1[i][1] + p1[(i + 1) % n1][1]) / 2)
        if _point_strictly_inside(m, p2, eps):
            return True
    for j in range(n2):
        m = ((p2[j][0] + p2[(j + 1) % n2][0]) / 2, (p2[j][1] + p2[(j + 1) % n2][1]) / 2)
        if _point_strictly_inside(m, p1, eps):
            return True

    # 3. Identical / coincident interior check using centroid of top triangle
    c1 = ((p1[0][0] + p1[1][0] + p1[14][0]) / 3, (p1[0][1] + p1[1][1] + p1[14][1]) / 3)
    if _point_strictly_inside(c1, p2, eps):
        return True
    return False


def validate_packing_df(df: pd.DataFrame) -> dict:
    """Validate a packing DataFrame with columns (x, y, deg). Returns metrics & overlap pairs."""
    polys = [tree_polygon(row.x, row.y, row.deg) for row in df.itertuples(index=False)]
    n = len(polys)
    overlaps: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if polygons_overlap(polys[i], polys[j]):
                overlaps.append((i, j))

    all_x = [p[0] for poly in polys for p in poly]
    all_y = [p[1] for poly in polys for p in poly]
    side = max(max(all_x) - min(all_x), max(all_y) - min(all_y))
    score = (side * side) / Decimal(n)
    density = (Decimal(n) * TREE_AREA) / (side * side)
    return {
        "n": n,
        "valid": len(overlaps) == 0,
        "overlap_pairs": overlaps,
        "side": float(side),
        "score": float(score),
        "density": float(density),
    }


def validate_packing_csv(csv_path: str | Path) -> dict:
    return validate_packing_df(pd.read_csv(csv_path))


def crosscheck_cpp_pairs(pairs_csv: str | Path) -> tuple[int, int]:
    """Compare C++ SAT results against independent exact Decimal polygon checks."""
    df = pd.read_csv(pairs_csv)
    mismatches = 0
    for row in df.itertuples(index=False):
        p1 = tree_polygon(row.x1, row.y1, row.deg1)
        p2 = tree_polygon(row.x2, row.y2, row.deg2)
        py_ov = int(polygons_overlap(p1, p2))
        if py_ov != int(row.cpp_overlap):
            mismatches += 1
    return len(df), mismatches


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "--crosscheck":
        total, bad = crosscheck_cpp_pairs(sys.argv[2])
        print(f"Cross-checked {total} random tree pairs: {bad} mismatches.")
        sys.exit(0 if bad == 0 else 1)
    elif len(sys.argv) >= 2:
        info = validate_packing_csv(sys.argv[1])
        print(info)
        sys.exit(0 if info["valid"] else 1)
