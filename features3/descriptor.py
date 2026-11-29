# -*- coding: utf-8 -*-
# Copyright (c) 2026 Phan Thanh An and Tran Anh Dung
# Institute of Mathematical and Computational Sciences (IMACS)
# Contact: Prof. Phan Thanh An <thanhan@hcmut.edu.vn>
#          Tran Anh Dung <tadung.sdh231@hcmut.edu.vn>
# Released under the MIT License (see LICENSE).
"""
features3/descriptor.py

Exact and discrete versions of the descriptor of the Feature 3 manuscript,

    w_i(x*) = int_Omega f(x - x*) chi_{V(x*) cap U_i(x*)}(x) dm(x),        (3)

for a planar environment Omega, obstacles O and a polar partition of the disk
B(0, R) into n rings and 2^k sectors (cells U_1, ..., U_N, N = n 2^k).

Geometry (all lengths in metres):
  * U_i(x*)    : polygon of the ring-sector cell, arcs approximated by chords
                 (ARC_POINTS points per full circle). The exact and the discrete
                 descriptors use the same cell polygons, so the comparison of
                 Theorem 4.? (consistency) is not affected by the chord error.
  * V(x*)      : visible part of Omega inside the disk, computed exactly for
                 polygonal obstacles: a point x is hidden iff the segment [x*, x]
                 meets an obstacle, i.e. x lies in an obstacle or in the shadow
                 of one of its edges. The shadow of an edge [a, b] seen from x* is
                 the quadrilateral a, b, b + t(b - x*), a + t(a - x*) with t large
                 enough to leave the disk. Edges through x* cast no shadow.
Exact integral:
  * f = 1      : area (shapely).
  * other f    : constrained Delaunay triangulation of V cap U_i, each triangle
                 refined to edge length <= h_quad and integrated with a degree-8
                 symmetric 16-point rule (Dunavant). Checked against the closed
                 forms of Examples 3.2-3.4 in tests/.
Discrete descriptor (Definition of W^h):
  * square grid of side s = h / sqrt(2) (cell diameter h), clipped to every
    U_i(x*); clipped pieces are split into connected parts; sample point = the
    centroid of the piece (or a point on the piece if the centroid falls
    outside it); w_i^h = sum f(y - x*) chi_V(y) m(C).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.strtree import STRtree

ARC_POINTS = 720           # points of a full circle in the cell polygons
_TOL = 1e-9


# ----------------------------------------------------------------- weights
@dataclass
class Weight:
    """Weight f(z), z = x - x*. `lip` = Lipschitz constant, `sup` = sup |f|."""
    name: str
    f: Callable[[np.ndarray, np.ndarray], np.ndarray]     # f(zx, zy), vectorised
    lip: float
    sup: float


def weight_one() -> Weight:
    return Weight("one", lambda zx, zy: np.ones_like(np.asarray(zx, float)), 0.0, 1.0)


def weight_gauss(sigma: float) -> Weight:
    """f(z) = exp(-|z|^2 / (2 sigma^2)); Lip(f) = 1 / (sigma sqrt(e)), sup f = 1."""
    s2 = 2.0 * sigma * sigma
    return Weight(f"gauss(sigma={sigma:g})",
                  lambda zx, zy: np.exp(-(np.asarray(zx) ** 2 + np.asarray(zy) ** 2) / s2),
                  1.0 / (sigma * math.sqrt(math.e)), 1.0)


def weight_gauss_unit_exp() -> Weight:
    """f(z) = exp(-|z|^2) as in Example 3.3 of the manuscript (Lip = sqrt(2/e))."""
    return Weight("exp(-|z|^2)",
                  lambda zx, zy: np.exp(-(np.asarray(zx) ** 2 + np.asarray(zy) ** 2)),
                  math.sqrt(2.0 / math.e), 1.0)


# ----------------------------------------------------------------- partition
@dataclass
class Partition:
    """Polar partition of B(0, R): radii r_1 < ... < r_n = R, 2^k equal sectors."""
    radii: Tuple[float, ...]
    n_sectors: int

    @property
    def R(self) -> float:
        return self.radii[-1]

    @property
    def N(self) -> int:
        return len(self.radii) * self.n_sectors

    @staticmethod
    def uniform(R: float, n: int, k: int) -> "Partition":
        return Partition(tuple(R * (j + 1) / n for j in range(n)), 2 ** k)

    def cell_index(self, ring: int, sector: int) -> int:
        return ring * self.n_sectors + sector

    def cells(self, center: Sequence[float]) -> List[Polygon]:
        """Cell polygons U_i(x*) (ring-major order, sectors counter-clockwise from +x)."""
        cx, cy = float(center[0]), float(center[1])
        out = []
        per = max(4, int(math.ceil(ARC_POINTS / self.n_sectors)))
        for j, r in enumerate(self.radii):
            r0 = 0.0 if j == 0 else self.radii[j - 1]
            for s in range(self.n_sectors):
                a0 = 2 * math.pi * s / self.n_sectors
                a1 = 2 * math.pi * (s + 1) / self.n_sectors
                t = np.linspace(a0, a1, per + 1)
                outer = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
                if r0 == 0.0:
                    pts = np.vstack([[cx, cy], outer])
                else:
                    inner = np.c_[cx + r0 * np.cos(t[::-1]), cy + r0 * np.sin(t[::-1])]
                    pts = np.vstack([outer, inner])
                out.append(Polygon(pts))
        return out

    def disk(self, center: Sequence[float]) -> Polygon:
        return shapely.union_all(self.cells(center))


# ----------------------------------------------------------------- environment
class Environment:
    """Omega (polygon or union of polygons) and polygonal obstacles O."""

    def __init__(self, omega, obstacles: Sequence[Polygon] = ()):
        self.omega = omega if not isinstance(omega, (list, tuple)) else shapely.union_all(list(omega))
        self.obstacles = [o for o in obstacles if o is not None and not o.is_empty]
        self._tree = STRtree(self.obstacles) if self.obstacles else None
        self.obstacle_union = shapely.union_all(self.obstacles) if self.obstacles else Polygon()

    def admissible(self, x: Sequence[float]) -> bool:
        """x in Omega and not in the interior of an obstacle."""
        p = Point(float(x[0]), float(x[1]))
        if not self.omega.buffer(1e-9).contains(p):
            return False
        return not (self.obstacles and self.obstacle_union.buffer(-1e-9).contains(p))

    def hidden(self, center: Sequence[float], radius: float):
        """Obstacles and their shadows inside B(center, radius) (polygon, may be empty)."""
        if not self.obstacles:
            return Polygon()
        c = np.array([float(center[0]), float(center[1])])
        disk = Point(*c).buffer(radius * 1.01, 64)
        idx = self._tree.query(disk)
        parts = []
        for o in (self.obstacles[i] for i in idx):
            parts.append(o)
            rings = [o.exterior] + list(o.interiors)
            for ring in rings:
                xy = np.asarray(ring.coords)
                for a, b in zip(xy[:-1], xy[1:]):
                    da, db = a - c, b - c
                    na, nb = np.hypot(*da), np.hypot(*db)
                    if na < _TOL or nb < _TOL:
                        continue                      # edge through x*: no shadow
                    if abs(da[0] * db[1] - da[1] * db[0]) < _TOL * max(na, nb):
                        continue                      # x* on the edge line: zero area
                    ta = 2.0 * radius / na + 1.0
                    tb = 2.0 * radius / nb + 1.0
                    q = Polygon([a, b, c + tb * db, c + ta * da])
                    if q.is_valid and q.area > 0:
                        parts.append(q)
        h = shapely.union_all(parts)
        return h.intersection(disk)

    def visible(self, center: Sequence[float], radius: float):
        """V(x*) cap B(x*, radius)."""
        c = (float(center[0]), float(center[1]))
        disk = Point(*c).buffer(radius * 1.01, 256)
        vis = self.omega.intersection(disk)
        hid = self.hidden(c, radius)
        if not hid.is_empty:
            vis = vis.difference(hid)
        return vis


# ----------------------------------------------------------------- quadrature
# Dunavant degree-8 rule, 16 points (barycentric a, b, c and weight), weights sum to 1
_D8 = np.array([
    [0.333333333333333, 0.333333333333333, 0.333333333333333, 0.144315607677787],
    [0.081414823414554, 0.459292588292723, 0.459292588292723, 0.095091634267285],
    [0.658861384496480, 0.170569307751760, 0.170569307751760, 0.103217370534718],
    [0.898905543365938, 0.050547228317031, 0.050547228317031, 0.032458497623198],
    [0.008394777409958, 0.263112829634638, 0.728492392955404, 0.027230314174435],
])


def _d8_points():
    pts, w = [], []
    for a, b, c, wt in _D8:
        perms = {(a, b, c), (b, a, c), (b, c, a), (c, b, a), (a, c, b), (c, a, b)}
        for p in perms:
            pts.append(p)
            w.append(wt)
    pts, w = np.array(pts), np.array(w)
    return pts, w / w.sum()


_QP, _QW = _d8_points()


def _refine_triangles(tri: np.ndarray, hmax: float) -> np.ndarray:
    """Split triangles (T, 3, 2) into 4 until every edge is <= hmax."""
    out = []
    todo = [tri]
    while todo:
        t = todo.pop()
        e = np.max(np.stack([np.linalg.norm(t[:, 0] - t[:, 1], axis=1),
                             np.linalg.norm(t[:, 1] - t[:, 2], axis=1),
                             np.linalg.norm(t[:, 2] - t[:, 0], axis=1)]), axis=0)
        ok = e <= hmax
        if ok.any():
            out.append(t[ok])
        t = t[~ok]
        if len(t):
            a, b, c = t[:, 0], t[:, 1], t[:, 2]
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            todo.append(np.concatenate([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1),
                                        np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)]))
    return np.concatenate(out) if out else np.zeros((0, 3, 2))


def integrate(geom, weight: Weight, center: Sequence[float], h_quad: float = 0.25) -> float:
    """int_geom f(x - center) dx."""
    if geom is None or geom.is_empty:
        return 0.0
    if weight.name == "one":
        return float(geom.area)
    tris = shapely.constrained_delaunay_triangles(geom)
    coords = [np.asarray(t.exterior.coords)[:3] for t in getattr(tris, "geoms", [])]
    if not coords:
        return 0.0
    T = _refine_triangles(np.asarray(coords, float), h_quad)
    area = 0.5 * np.abs((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1])
                        - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1]))
    P = np.einsum("qj,tjd->tqd", _QP, T)                       # (T, Q, 2)
    fv = weight.f(P[..., 0] - center[0], P[..., 1] - center[1])
    return float(np.sum(area * (fv @ _QW)))


# ----------------------------------------------------------------- descriptors
def exact_descriptor(env: Environment, part: Partition, center: Sequence[float],
                     weight: Weight, h_quad: Optional[float] = None,
                     return_sets: bool = False):
    """W(x*) by (3), with E_i = V(x*) cap U_i(x*)."""
    c = (float(center[0]), float(center[1]))
    vis = env.visible(c, part.R)
    cells = part.cells(c)
    E = [vis.intersection(u) for u in cells]
    hq = h_quad if h_quad is not None else part.R / 4.0     # f smooth on the scale of R
    W = np.array([integrate(e, weight, c, hq) for e in E])
    if return_sets:
        return W, E, vis
    return W


def discrete_descriptor(env: Environment, part: Partition, center: Sequence[float],
                        weight: Weight, h: float, vis=None,
                        offset: Tuple[float, float] = (0.0, 0.0)) -> Tuple[np.ndarray, Dict]:
    """W^h(x*): grid cells of diameter h clipped to each U_i(x*), centroid sampling.

    offset: shift of the grid relative to x*, in units of the square side (0..1).
    Nested grids (h, h/2, ...) aligned with x* keep the same position relative to a
    straight piece of the boundary of V(x*); a random offset avoids that artefact.
    """
    c = np.array([float(center[0]), float(center[1])])
    if vis is None:
        vis = env.visible(c, part.R)
    shapely.prepare(vis)
    s = h / math.sqrt(2.0)
    R = part.R
    # grid anchored at the centre (plus the optional offset)
    m = int(math.ceil(R / s)) + 1
    g = (np.arange(-m - 1, m) * s)
    X0, Y0 = np.meshgrid(g + offset[0] * s, g + offset[1] * s)
    X0, Y0 = X0.ravel(), Y0.ravel()
    X1, Y1 = X0 + s, Y0 + s
    # distance range of each square from the centre (local coordinates)
    nx = np.clip(0.0, X0, X1)
    ny = np.clip(0.0, Y0, Y1)
    dmin = np.hypot(nx, ny)
    dmax = np.hypot(np.maximum(np.abs(X0), np.abs(X1)), np.maximum(np.abs(Y0), np.abs(Y1)))
    keep = dmin < R
    X0, Y0, X1, Y1, dmin, dmax = X0[keep], Y0[keep], X1[keep], Y1[keep], dmin[keep], dmax[keep]
    tol = max(1e-6, 4 * R * (1 - math.cos(math.pi / ARC_POINTS)))
    radii = np.array((0.0,) + part.radii)
    ring_of = np.searchsorted(radii, (dmin + dmax) / 2.0, side="right") - 1
    ring_of = np.clip(ring_of, 0, len(part.radii) - 1)
    r_in, r_out = radii[ring_of], radii[ring_of + 1]
    in_ring = (dmin >= r_in + tol) | (ring_of == 0)
    in_ring &= dmax <= r_out - tol
    # angular test: all four corners in the same sector and away from the sector edges
    S = part.n_sectors
    cx = np.stack([X0, X1, X1, X0], 1)
    cy = np.stack([Y0, Y0, Y1, Y1], 1)
    ang = np.mod(np.arctan2(cy, cx), 2 * np.pi)
    sec = np.floor(ang / (2 * np.pi / S)).astype(int) % S
    same = np.all(sec == sec[:, :1], axis=1)
    # distance from the square to the two radial lines of its sector
    s0 = sec[:, 0]
    full = in_ring & same & (dmin > tol)
    a_lo = 2 * np.pi * s0 / S
    a_hi = 2 * np.pi * (s0 + 1) / S
    for a in (a_lo, a_hi):
        # signed distance of the corners to the line through 0 with direction a
        dist = np.abs(-np.sin(a)[:, None] * cx + np.cos(a)[:, None] * cy)
        full &= dist.min(axis=1) > tol
    W = np.zeros(part.N)
    # full squares: one cell each
    if full.any():
        yx = (X0[full] + X1[full]) / 2 + c[0]
        yy = (Y0[full] + Y1[full]) / 2 + c[1]
        vis_ok = shapely.contains_xy(vis, yx, yy)
        fv = weight.f(yx - c[0], yy - c[1]) * vis_ok * (s * s)
        idx = ring_of[full] * S + s0[full]
        np.add.at(W, idx, fv)
    n_full = int(full.sum())
    # boundary squares: clip to every cell
    bx = ~full
    n_pieces = 0
    if bx.any():
        sq = shapely.box(X0[bx] + c[0], Y0[bx] + c[1], X1[bx] + c[0], Y1[bx] + c[1])
        tree = STRtree(sq)
        for i, u in enumerate(part.cells(c)):
            hit = tree.query(u, predicate="intersects")
            if hit.size == 0:
                continue
            pieces = shapely.intersection(sq[hit], u)
            parts = []
            for p in pieces:
                if p.is_empty:
                    continue
                if isinstance(p, (MultiPolygon, shapely.GeometryCollection)):
                    parts.extend(g for g in p.geoms if g.geom_type == "Polygon" and g.area > 0)
                elif p.geom_type == "Polygon" and p.area > 0:
                    parts.append(p)
            if not parts:
                continue
            parts = np.asarray(parts, dtype=object)
            area = shapely.area(parts)
            cen = shapely.centroid(parts)
            inside = shapely.covers(parts, cen)
            if not inside.all():
                cen[~inside] = shapely.point_on_surface(parts[~inside])
            px, py = shapely.get_x(cen), shapely.get_y(cen)
            vis_ok = shapely.contains_xy(vis, px, py)
            W[i] += float(np.sum(weight.f(px - c[0], py - c[1]) * vis_ok * area))
            n_pieces += len(parts)
    return W, {"h": h, "side": s, "full_cells": n_full, "boundary_pieces": n_pieces}


# ----------------------------------------------------------------- helpers
def symmetric_difference_measure(E_a: Sequence, E_b: Sequence) -> np.ndarray:
    return np.array([a.symmetric_difference(b).area if not (a.is_empty and b.is_empty) else 0.0
                     for a, b in zip(E_a, E_b)])


def boundary_length_in_disk(vis, center: Sequence[float], radius: float) -> float:
    """H^1 of the part of the boundary of V(x*) inside the open disk (finite Minkowski content)."""
    if vis.is_empty:
        return 0.0
    d = Point(float(center[0]), float(center[1])).buffer(radius * (1 - 1e-6), 256)
    return float(vis.boundary.intersection(d).length)


def neighbourhood_measure(vis, center: Sequence[float], radius: float, r: float) -> float:
    """m(N_r(boundary V(x*)) cap U(x*))."""
    if vis.is_empty:
        return 0.0
    disk = Point(float(center[0]), float(center[1])).buffer(radius, 256)
    b = vis.boundary.intersection(disk.buffer(-1e-9))
    return float(b.buffer(r, 16).intersection(disk).area)
