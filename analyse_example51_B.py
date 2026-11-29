# -*- coding: utf-8 -*-
# Copyright (c) 2026 Phan Thanh An and Tran Anh Dung
# Institute of Mathematical and Computational Sciences (IMACS)
# Released under the MIT License (see LICENSE).
"""Example 5.1, setting B: occlusion by the no-fly zone at a vertex of building 11 (tables, no figure).

Omega = union of the building polygons, O = no-fly zone, x* = the vertex of
building 11 closest to the zone (results_example51/B/points.csv). Compares the
descriptor with and without the obstacle:

  - area of Omega cap B(x*, R) and its part hidden by the no-fly zone, against R
    (Table 2 of the manuscript),
  - w_i(x*) for R = R_B, (n,k) = (3,3), f = 1, with and without the zone, and the
    buildings in each cell that changes (Table 3),
and estimates the Lipschitz ratio at x* without the obstacle, with the same
displacements as run_example51.job_lipschitz, to separate the effect of the
occlusion.
Output: results_example51/B/occlusion.json, results_example51/B/radius_table.csv
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from shapely.geometry import Point

import run_example51 as E
from features3.descriptor import Environment, Partition, exact_descriptor, weight_gauss, weight_one

RADII = np.arange(10.0, 300.0 + 1e-9, 5.0)
TABLE_RADII = [100.0, 150.0, 180.0, 215.0, 250.0]


def hidden_by_building(env, buildings, c, R):
    disk = Point(c).buffer(R, 256)
    vis = env.visible(c, R)
    out = {}
    for i, b in enumerate(buildings, start=1):
        a = b.intersection(disk).area
        if a > 1.0:
            out[i] = (a, b.intersection(disk).difference(vis).area)
    return out


def lip_ratio(env, c, R, n, k, wgt):
    """max over admissible y = c + delta*u of ||W(y)-W(c)||_2 / delta (same y as job_lipschitz)."""
    part = Partition.uniform(R, n, k)
    W0 = exact_descriptor(env, part, c, wgt)
    best = 0.0
    for d in E.DELTAS:
        for j in range(E.N_DIRS):
            y = (c[0] + d * math.cos(2 * math.pi * j / E.N_DIRS), c[1] + d * math.sin(2 * math.pi * j / E.N_DIRS))
            if env.admissible(y):
                best = max(best, float(np.linalg.norm(exact_descriptor(env, part, y, wgt) - W0) / d))
    return best


def main():
    buildings, nfz, frame = E.load_map()
    env, R = E.make_setting("B", buildings, nfz, frame)
    env0 = Environment(env.omega, [])                      # same Omega, no obstacle
    p = pd.read_csv(os.path.join(E.OUT, "B", "points.csv")).iloc[0]
    c = (float(p.x), float(p.y))

    # (a) radius sweep
    tot, hid, first = [], [], {}
    for r in RADII:
        hb = hidden_by_building(env, buildings, c, r)
        tot.append(sum(a for a, _ in hb.values()))
        hid.append(sum(h for _, h in hb.values()))
        for i, (a, h) in hb.items():
            if h > 0.5 * a and i not in first:
                first[i] = float(r)                         # radius at which building i is mostly hidden
    at_R = hidden_by_building(env, buildings, c, R)

    # (b) descriptor with and without the no-fly zone
    part = Partition.uniform(R, 3, 3)
    W1 = exact_descriptor(env, part, c, weight_one())
    W0 = exact_descriptor(env0, part, c, weight_one())

    # Lipschitz ratio without the obstacle (with it: results_example51/B/lipschitz.csv)
    lip = pd.read_csv(os.path.join(E.OUT, "B", "lipschitz.csv"))
    ratios = []
    for (n, k) in E.NK_LIST:
        for wname, wgt in (("one", weight_one()), ("gauss", weight_gauss(R / 2.0))):
            g = lip[(lip.n == n) & (lip.k == k) & lip.weight.str.startswith(wname)]
            with_o = float((g.dW_l2 / g.delta).max())
            ratios.append({"n": n, "k": k, "weight": wname, "L_emp_with_nfz": with_o,
                           "L_emp_without_nfz": lip_ratio(env0, c, R, n, k, wgt)})

    S = {"x": c[0], "y": c[1], "building": int(p.building), "dist_to_nfz_m": float(p.d0), "R_m": R,
         "omega_in_disk_m2": float(sum(a for a, _ in at_R.values())),
         "hidden_m2": float(sum(h for _, h in at_R.values())),
         "per_building_at_R": {str(i): {"area": a, "hidden": h} for i, (a, h) in at_R.items()},
         "radius_building_mostly_hidden": {str(i): r for i, r in sorted(first.items(), key=lambda t: t[1])},
         "first_radius_hidden_positive": float(next(r for r, h in zip(RADII, hid) if h > 1.0)),
         "W33_one_with": W1.tolist(), "W33_one_without": W0.tolist(),
         "W33_l1_with": float(W1.sum()), "W33_l1_without": float(W0.sum()),
         "cells_changed": [int(i) for i in np.where(W0 - W1 > 1.0)[0]],
         "lipschitz": ratios}
    rows = []
    for r in TABLE_RADII:
        hb = hidden_by_building(env, buildings, c, r)
        a_ = sum(a for a, _ in hb.values())
        h_ = sum(h for _, h in hb.values())
        rows.append({"R": r, "area": a_, "hidden": h_, "hidden_pct": 100 * h_ / a_ if a_ else 0.0,
                     "hidden_entirely": " ".join(str(i) for i, (a, h) in hb.items() if a > 0 and h >= a - 0.5),
                     "hidden_in_part": " ".join(str(i) for i, (a, h) in hb.items() if 0.5 < h < a - 0.5)})
    pd.DataFrame(rows).to_csv(os.path.join(E.OUT, "B", "radius_table.csv"), index=False)
    cells = part.cells(c)
    vis = env.visible(c, R)
    S["changed_cells"] = []
    for i in S["cells_changed"]:
        ring, sec = divmod(i, part.n_sectors)
        S["changed_cells"].append({
            "index": i, "ring": ring, "sector": sec, "with": float(W1[i]), "without": float(W0[i]),
            "buildings": {str(k): {"area": float(bb.intersection(cells[i]).area),
                                   "visible": float(bb.intersection(cells[i]).intersection(vis).area)}
                          for k, bb in enumerate(buildings, start=1) if bb.intersection(cells[i]).area > 0.5}})
    json.dump(S, open(os.path.join(E.OUT, "B", "occlusion.json"), "w"), indent=2)

    print(json.dumps({k: v for k, v in S.items() if not k.startswith("W33_one")}, indent=1))
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    for cc in S["changed_cells"]:
        print(cc)
    print("W with   :", np.round(W1, 0).tolist())
    print("W without:", np.round(W0, 0).tolist())


if __name__ == "__main__":
    sys.exit(main())
