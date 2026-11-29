# -*- coding: utf-8 -*-
# Copyright (c) 2026 Phan Thanh An and Tran Anh Dung
# Institute of Mathematical and Computational Sciences (IMACS)
# Released under the MIT License (see LICENSE).
"""Example 5.1: check of the Poincare-Wirtinger inequality (Theorem 3.6) with p = 2.

For each point x* of settings A and B, Omega' = B(x*, 0.5) cap Omega (here a
part of the building of x*). If Omega' is convex, the Payne-Weinberger
inequality gives the explicit constant C(Omega', 2) = diam(Omega') / pi.
W ((n,k) = (3,3), f = 1) is evaluated on a grid of step 0.05 m in Omega';
||W - W_bar||_{L^2} and ||grad W||_{L^2} are approximated by grid sums
(central differences, one-sided at the border of the grid).
Output: results_example51/<setting>/poincare.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from shapely.geometry import Point

import run_example51 as E
from features3.descriptor import Partition, exact_descriptor, weight_one

STEP = 0.05
RHO = 0.5


def one_point(env, R, x, y):
    part = Partition.uniform(R, 3, 3)
    om = Point(x, y).buffer(RHO, 256).intersection(env.omega)
    convex = abs(om.convex_hull.area - om.area) < 1e-6 * om.area
    g = np.arange(-RHO, RHO + 1e-9, STEP)
    idx = {}
    for i, a in enumerate(g):
        for j, b in enumerate(g):
            p = (x + a, y + b)
            if a * a + b * b <= RHO ** 2 + 1e-12 and env.admissible(p):
                idx[(i, j)] = p
    keys = list(idx)
    Ws = {k: exact_descriptor(env, part, idx[k], weight_one()) for k in keys}
    A = np.array([Ws[k] for k in keys])
    Wbar = A.mean(axis=0)
    l2_dev = np.sqrt(STEP ** 2 * ((A - Wbar) ** 2).sum())
    grad2 = 0.0
    for (i, j) in keys:
        for di, dj in ((1, 0), (0, 1)):
            fwd, bwd = (i + di, j + dj), (i - di, j - dj)
            if fwd in Ws and bwd in Ws:
                d = (Ws[fwd] - Ws[bwd]) / (2 * STEP)
            elif fwd in Ws:
                d = (Ws[fwd] - Ws[(i, j)]) / STEP
            elif bwd in Ws:
                d = (Ws[(i, j)] - Ws[bwd]) / STEP
            else:
                d = np.zeros_like(Wbar)
            grad2 += (d ** 2).sum()
    l2_grad = np.sqrt(STEP ** 2 * grad2)
    pts = np.array([idx[k] for k in keys])
    diam = float(np.max(np.linalg.norm(pts[:, None] - pts[None], axis=2)))
    diam_exact = float(max(Point(a).distance(Point(b)) for a in om.exterior.coords for b in om.exterior.coords))
    return {"points": len(keys), "convex": bool(convex), "area": om.area, "diam": diam_exact,
            "l2_dev": float(l2_dev), "l2_grad": float(l2_grad),
            "C_emp": float(l2_dev / l2_grad) if l2_grad > 0 else np.nan,
            "C_PW": diam_exact / np.pi}


def main():
    buildings, nfz, frame = E.load_map()
    for st in sys.argv[1:] or ["A", "B"]:
        env, R = E.make_setting(st, buildings, nfz, frame)
        pts = pd.read_csv(os.path.join(E.OUT, st, "points.csv")) if st == "B" else pd.read_csv(os.path.join(E.OUT, "points.csv"))
        rows = []
        for _, r in pts.iterrows():
            d = one_point(env, R, float(r.x), float(r.y))
            d.update({"vertex": int(r.vertex) if "vertex" in r else int(_), "building": int(r.building)})
            rows.append(d)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(E.OUT, st, "poincare.csv"), index=False)
        c = df[df.convex]
        print(f"[{st}] {len(df)} points, convex Omega' at {len(c)}; "
              f"C_emp/C_PW median {np.median(c.C_emp / c.C_PW):.3f}, max {np.max(c.C_emp / c.C_PW):.3f}; "
              f"C_emp median {df.C_emp.median():.4f} m, diam {df['diam'].min():.3f}-{df['diam'].max():.3f} m; "
              f"||W-Wbar|| median {df.l2_dev.median():.4f}, ||grad W|| median {df.l2_grad.median():.4f}")
        if len(df) - len(c):
            print("  non-convex at buildings", df[~df.convex].building.tolist())


if __name__ == "__main__":
    main()
