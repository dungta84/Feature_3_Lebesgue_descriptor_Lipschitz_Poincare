# -*- coding: utf-8 -*-
# Copyright (c) 2026 Phan Thanh An and Tran Anh Dung
# Institute of Mathematical and Computational Sciences (IMACS)
# Contact: Prof. Phan Thanh An <thanhan@hcmut.edu.vn>
#          Tran Anh Dung <tadung.sdh231@hcmut.edu.vn>
# Released under the MIT License (see LICENSE).
"""
run_example51.py -- Example 5.1 of the Feature 3 manuscript
("Lebesgue Integral Shape Descriptors: Lipschitz Stability and Poincare
Inequalities with Applications to UAV Localization").

Same reference map, buildings and no-fly zone as Examples 4.2-4.3 of Feature 1
(references/refmap.png, HSV threshold 18, minimum area 2850 px, COCH polygons,
2.445496 px/m, data/references/non_fly_zone.csv). Lengths in metres.

Two settings. In the manuscript Omega = Omega_b cup O, where Omega_b is the union
of the 12 building polygons and O the no-fly zone (Section 2 requires O in Omega).
The code passes Omega_b to Environment: buildings and zone are disjoint and no
point of O is visible, so V(x*) and W are the same (checked: max relative
difference 1e-16 over both settings, both partitions and both weights).
The consistency part (W^h, Theorem 4.5) is computed but not reported in the
manuscript: Definition 4.1 requires U(x*) in Omega, which fails here.
  A  "Feature 1"  : R = 5.83 m (the radius of Examples 4.2-4.3); points x* = four
                    extreme COCH vertices per building (extreme x+y and x-y), 48.
  B  "occlusion"  : one point x* = the vertex of building 11 closest to the no-fly
                    zone (12.7 m from it) and R = 250 m, so that B(x*, R) reaches
                    the buildings behind the zone; the segment from x* to them
                    crosses O, so they are not in V(x*) (definition (2)).
Partition n = k = 3 (N = 24) and n = k = 5 (N = 160).
Weights: f = 1 and f(z) = exp(-|z|^2/(2 sigma^2)), sigma = R/2.

Parts (one CSV each in results_example51/<setting>/):
  1. consistency.csv  Theorem 4.? (consistency): |W^h - W|_1 for h = R/8 ... R/128,
                      several random grid offsets, with the bound of the proof
                      Lip(f) m(U) h + 2 sup|f| m(N_h(dV) cap U) and the constant
                      C = Lip(f) m(U) + 4 sup|f| H^1(dV cap U).
  2. lipschitz.csv    Theorem 3.1: |W(y) - W(x*)| / |y - x*| for |y - x*| = delta,
                      16 directions, admissible y only, against
                      sqrt(N) (Lip(f) K + sup|f| M), K = max_i m(E_i), M = max_i
                      m(E_i(y) sym.diff. E_i(x*)) / |y - x*|.
  3. oscillation.csv  Theorem 3.2: sup |W - W_bar| on Omega' = B(x*, rho) cap
                      (admissible set), against diam(Omega') L_Omega'.
Figures: figures/*.pdf, *.png. A LaTeX paragraph with the numbers:
results_example51/example51_numbers.tex.

Usage:
  python run_example51.py                     all parts, both settings
  python run_example51.py --quick             fewer points (smoke test)
  python run_example51.py --settings A        one setting
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon, box

from features.core import load_nofly_csv_as_polygons, och_vertex_types
from features.task_reference import _prepare_reference_analyzer, replace_polygons_by_nfz
from features3.descriptor import (Environment, Partition, discrete_descriptor, exact_descriptor,
                                  boundary_length_in_disk, neighbourhood_measure,
                                  symmetric_difference_measure, weight_gauss, weight_one)

REFERENCE_IMAGE = os.path.join("references", "refmap.png")
NOFLY_CSV = os.path.join("data", "references", "non_fly_zone.csv")
PX_PER_METER = 2.445496
REF_THRESH, REF_MIN_AREA = 18, 2850
R_FEATURE1 = 5.827038768413443          # results_examples/ex4_3/radius.json of Feature 1
OUT = "results_example51"
EPS_FEATURE1_PX2 = 32.0                 # tolerance of Feature 1 (Example 4.2), px^2

DELTAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
N_DIRS = 16
N_OFFSETS = 4
H_FRACTIONS = [8, 16, 32, 64, 128]       # h = R / fraction
H_FRACTIONS_B = [8, 16, 32, 64, 128, 256, 512]   # setting B: R = 250 m, so go down to h ~ 0.5 m
NK_LIST = [(3, 3), (5, 5)]
RHO_OSC, STEP_OSC = 0.5, 0.05


# ---------------------------------------------------------------- data
def load_map():
    ref = _prepare_reference_analyzer(REFERENCE_IMAGE, PX_PER_METER, True, REF_THRESH)
    ref.extract_polygons(min_area=REF_MIN_AREA, border_margin=0, object_polygon_mode="och")
    nfz = load_nofly_csv_as_polygons(NOFLY_CSV)
    polys, _, _ = replace_polygons_by_nfz(list(ref.polygons), nfz, drop_if_intersects=True)
    nfz_set = {p.wkb for p in nfz}
    buildings = [p for p in polys if p.wkb not in nfz_set]
    s = 1.0 / PX_PER_METER
    to_m = lambda g: affinity.scale(g, xfact=s, yfact=s, origin=(0, 0))
    h, w = ref.image_shape
    return ([to_m(p) for p in buildings], [to_m(p) for p in nfz],
            box(0, 0, w * s, h * s))


def corner_vertices(buildings):
    """Four extreme COCH vertices per building: extreme x+y and x-y."""
    pts = []
    for b_id, p in enumerate(buildings, start=1):
        xy = np.asarray(p.exterior.coords)[:-1]
        types = np.array(och_vertex_types(xy))
        cv = xy[types == "convex"]
        if len(cv) == 0:
            cv = xy
        chosen = {}
        # image coordinates: x east, y south
        for name, key in (("NW", cv[:, 0] + cv[:, 1]), ("SE", -(cv[:, 0] + cv[:, 1])),
                          ("NE", -(cv[:, 0] - cv[:, 1])), ("SW", cv[:, 0] - cv[:, 1])):
            j = int(np.argmin(key))
            chosen[name] = (float(cv[j, 0]), float(cv[j, 1]))
        for name, (x, y) in chosen.items():
            pts.append({"building": b_id, "corner": name, "x": x, "y": y})
    return pd.DataFrame(pts).drop_duplicates(subset=["x", "y"]).reset_index(drop=True)


R_B = 250.0          # setting B: radius reaching the buildings behind the no-fly zone
B_BUILDING = 11      # setting B: x* is the vertex of this building closest to the no-fly zone


def points_for_setting(setting, verts, env):
    """Setting A: all COCH vertices. Setting B: the single vertex of building
    B_BUILDING closest to the no-fly zone (d0 = its distance to the zone)."""
    out = verts.copy()
    out["d0"] = [float(env.obstacle_union.distance(Point(r.x, r.y))) for _, r in out.iterrows()]
    if setting == "A":
        return out
    q = out[out.building == B_BUILDING]
    return q.loc[[q.d0.idxmin()]]


def make_setting(name, buildings, nfz, frame):
    env = Environment(shapely.union_all(buildings), nfz)
    return env, (R_FEATURE1 if name == "A" else R_B)


# ---------------------------------------------------------------- workers
_G = {}


def _init(setting, quick):
    buildings, nfz, frame = load_map()
    env, R = make_setting(setting, buildings, nfz, frame)
    _G.update(env=env, R=R, quick=quick, setting=setting)


def _weights(R):
    return [weight_one(), weight_gauss(R / 2.0)]


def job_consistency(args):
    vid, x, y = args
    env, R = _G["env"], _G["R"]
    rng = np.random.default_rng(1000 + vid)
    rows = []
    full = H_FRACTIONS_B if _G["setting"] == "B" else H_FRACTIONS
    fr = full[:3] if _G["quick"] else full
    n_off = 2 if _G["quick"] else N_OFFSETS
    for (n, k) in NK_LIST:
        part = Partition.uniform(R, n, k)
        vis = env.visible((x, y), R)
        H1 = boundary_length_in_disk(vis, (x, y), R)
        mU = sum(u.area for u in part.cells((x, y)))
        for wgt in _weights(R):
            W = exact_descriptor(env, part, (x, y), wgt)
            for f in fr:
                h = R / f
                nb = neighbourhood_measure(vis, (x, y), R, h)
                errs = []
                for _ in range(n_off):
                    off = tuple(rng.random(2))
                    Wh, _ = discrete_descriptor(env, part, (x, y), wgt, h, vis=vis, offset=off)
                    errs.append(float(np.abs(Wh - W).sum()))
                rows.append({"vertex": vid, "n": n, "k": k, "N": part.N, "weight": wgt.name,
                             "h": h, "err_l1_mean": float(np.mean(errs)),
                             "err_l1_max": float(np.max(errs)),
                             "W_l1": float(np.abs(W).sum()),
                             "bound_proof": wgt.lip * mU * h + 2 * wgt.sup * nb,
                             "C_theorem": wgt.lip * mU + 4 * wgt.sup * H1,
                             "H1_boundary": H1, "m_U": mU, "m_Nh": nb})
    return rows


def job_lipschitz(args):
    vid, x, y = args
    env, R = _G["env"], _G["R"]
    rows = []
    dirs = [(math.cos(2 * math.pi * j / N_DIRS), math.sin(2 * math.pi * j / N_DIRS))
            for j in range(N_DIRS)]
    deltas = DELTAS[1::2] if _G["quick"] else DELTAS
    for (n, k) in NK_LIST:
        part = Partition.uniform(R, n, k)
        for wgt in _weights(R):
            W0, E0, _ = exact_descriptor(env, part, (x, y), wgt, return_sets=True)
            for d in deltas:
                for j, (ux, uy) in enumerate(dirs):
                    yx, yy = x + d * ux, y + d * uy
                    if not env.admissible((yx, yy)):
                        continue
                    W1, E1, _ = exact_descriptor(env, part, (yx, yy), wgt, return_sets=True)
                    sd = symmetric_difference_measure(E0, E1)
                    K = max(max(e.area for e in E0), max(e.area for e in E1))
                    rows.append({"vertex": vid, "n": n, "k": k, "N": part.N, "weight": wgt.name,
                                 "delta": d, "dir": j,
                                 "dW_l2": float(np.linalg.norm(W1 - W0)),
                                 "dW_l1": float(np.abs(W1 - W0).sum()),
                                 "max_symdiff": float(sd.max()), "K": K,
                                 "lip_f": wgt.lip, "sup_f": wgt.sup})
    return rows


def job_oscillation(args):
    vid, x, y = args
    env, R = _G["env"], _G["R"]
    part = Partition.uniform(R, 3, 3)
    wgt = weight_one()
    step = STEP_OSC * (2 if _G["quick"] else 1)
    g = np.arange(-RHO_OSC, RHO_OSC + 1e-9, step)
    pts = [(x + a, y + b) for a in g for b in g
           if a * a + b * b <= RHO_OSC ** 2 + 1e-12 and env.admissible((x + a, y + b))]
    if len(pts) < 3:
        return []
    Ws = np.array([exact_descriptor(env, part, p, wgt) for p in pts])
    P = np.asarray(pts)
    Wbar = Ws.mean(axis=0)
    dev = np.linalg.norm(Ws - Wbar, axis=1)
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    dW = np.linalg.norm(Ws[:, None, :] - Ws[None, :, :], axis=2)
    mask = D > 1e-12
    L = float(np.max(dW[mask] / D[mask]))
    diam = float(D.max())
    return [{"vertex": vid, "points": len(pts), "osc_sup": float(dev.max()),
             "osc_l1_mean": float(dev.mean()), "L_emp": L, "diam": diam,
             "bound_sup": diam * L}]


def run_pool(job, items, setting, quick, workers):
    out = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(setting, quick)) as ex:
        for rows in ex.map(job, items, chunksize=1):
            out.extend(rows)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figures
def figures(setting, outdir, cons, lip, verts, env, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)
    # only a geometric figure: the statistics are reported in summary.json and example51_numbers.tex
    # visibility illustration at one vertex
    # the point whose disk meets the most obstacles (most shadows)
    cnt = [sum(o.intersects(Point(r.x, r.y).buffer(R)) for o in env.obstacles) for _, r in verts.iterrows()]
    v = verts.iloc[int(np.argmax(cnt))]
    part = Partition.uniform(R, 3, 3)
    vis = env.visible((v.x, v.y), R)
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    win = Point(v.x, v.y).buffer(R * 1.3)
    for o in env.obstacles:
        if o.intersects(win):
            g = o.intersection(win)
            for gg in getattr(g, "geoms", [g]):
                if gg.geom_type == "Polygon":
                    ax.fill(*gg.exterior.xy, color="0.55", lw=0)
    om = env.omega.intersection(win)
    for gg in getattr(om, "geoms", [om]):
        if gg.geom_type == "Polygon":
            ax.plot(*gg.exterior.xy, color="0.3", lw=0.6)
    for gg in getattr(vis, "geoms", [vis]):
        if gg.geom_type == "Polygon":
            ax.fill(*gg.exterior.xy, color="#9ecae1", alpha=0.7, lw=0)
            for hole in gg.interiors:
                ax.fill(*hole.xy, color="white", lw=0)
    for u in part.cells((v.x, v.y)):
        ax.plot(*u.exterior.xy, color="#08519c", lw=0.5)
    ax.plot(v.x, v.y, "r*", ms=10)
    ax.set_aspect("equal")
    ax.set_xlim(v.x - 1.25 * R, v.x + 1.25 * R)
    ax.set_ylim(v.y + 1.25 * R, v.y - 1.25 * R)     # image orientation
    ax.set_title(f"setting {setting}: V(x*) (blue), obstacles (grey)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figures", "visibility.pdf"))
    fig.savefig(os.path.join(outdir, "figures", "visibility.png"), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- summary
def slope(h, e):
    h, e = np.asarray(h), np.asarray(e)
    ok = e > 0
    return float(np.polyfit(np.log(h[ok]), np.log(e[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")


def summarise(setting, cons, lip, osc, R):
    S = {"setting": setting, "R_m": R, "vertices": int(cons.vertex.nunique())}
    S["consistency"] = []
    for (n, k, w), g in cons.groupby(["n", "k", "weight"]):
        m = g.groupby("h").agg(err=("err_l1_max", "mean"), bnd=("bound_proof", "mean"),
                               W=("W_l1", "mean")).reset_index()
        viol = int((g.err_l1_max > g.bound_proof + 1e-9).sum())
        C = g.groupby("vertex").C_theorem.first()
        S["consistency"].append({
            "n": int(n), "k": int(k), "weight": w, "slope": slope(m.h, m.err),
            "h": m.h.tolist(), "err_mean_of_max": m.err.tolist(), "bound_mean": m.bnd.tolist(),
            "rel_err_at_finest": float(m.err.iloc[0] / m.W.iloc[0]),
            "bound_violations": viol, "cases": int(len(g)),
            "C_theorem_median": float(C.median()), "C_theorem_max": float(C.max())})
    S["lipschitz"] = []
    eps_m2 = EPS_FEATURE1_PX2 / PX_PER_METER ** 2
    for (n, k, w), g in lip.groupby(["n", "k", "weight"]):
        rows = []
        for v, gv in g.groupby("vertex"):
            M = float((gv.max_symdiff / gv.delta).max())
            K = float(gv.K.max())
            Nn = int(gv.N.iloc[0])
            bound = math.sqrt(Nn) * (gv.lip_f.iloc[0] * K + gv.sup_f.iloc[0] * M)
            L2 = float((gv.dW_l2 / gv.delta).max())
            L1 = float((gv.dW_l1 / gv.delta).max())
            rows.append((L2, bound, L1, M, K))
        a = np.array(rows)
        S["lipschitz"].append({
            "n": int(n), "k": int(k), "weight": w, "vertices": int(len(a)),
            "L_emp_median": float(np.median(a[:, 0])), "L_emp_max": float(a[:, 0].max()),
            "bound_median": float(np.median(a[:, 1])), "bound_ratio_max": float((a[:, 0] / a[:, 1]).max()),
            "violations": int((a[:, 0] > a[:, 1] + 1e-9).sum()),
            "M_median": float(np.median(a[:, 3])), "K_median": float(np.median(a[:, 4])),
            "L1_emp_median": float(np.median(a[:, 2])),
            "delta_tolerated_median_m": float(eps_m2 / np.median(a[:, 2])) if np.median(a[:, 2]) > 0 else None,
            "eps_m2": eps_m2})
    if len(osc):
        S["oscillation"] = {"vertices": int(len(osc)), "rho_m": RHO_OSC,
                            "osc_sup_median": float(osc.osc_sup.median()),
                            "bound_median": float(osc.bound_sup.median()),
                            "ratio_max": float((osc.osc_sup / osc.bound_sup).max()),
                            "L_emp_median": float(osc.L_emp.median()),
                            "violations": int((osc.osc_sup > osc.bound_sup + 1e-9).sum())}
    return S


def latex_numbers(summaries, path):
    lines = ["% Numbers for Example 5.1, generated by run_example51.py", ""]
    for S in summaries:
        lines.append(f"% ---- setting {S['setting']} (R = {S['R_m']:.2f} m, {S['vertices']} points x*)")
        for c in S["consistency"]:
            lines.append(f"% consistency n={c['n']} k={c['k']} f={c['weight']}: slope {c['slope']:.2f}, "
                         f"mean err at h={c['h'][0]:.3f} m: {c['err_mean_of_max'][0]:.4f} m^2 "
                         f"({100 * c['rel_err_at_finest']:.2f}% of |W|_1), bound violations "
                         f"{c['bound_violations']}/{c['cases']}, C median {c['C_theorem_median']:.1f}")
        for c in S["lipschitz"]:
            lines.append(f"% lipschitz n={c['n']} k={c['k']} f={c['weight']}: L_emp median "
                         f"{c['L_emp_median']:.2f} (max {c['L_emp_max']:.2f}) m, bound median "
                         f"{c['bound_median']:.2f} m, max ratio {c['bound_ratio_max']:.2f}, violations "
                         f"{c['violations']}, tolerated vertex error for eps={c['eps_m2']:.2f} m^2: "
                         f"{c['delta_tolerated_median_m']}")
        if "oscillation" in S:
            o = S["oscillation"]
            lines.append(f"% oscillation rho={o['rho_m']} m: sup|W-Wbar| median {o['osc_sup_median']:.3f}, "
                         f"bound median {o['bound_median']:.3f}, max ratio {o['ratio_max']:.2f}, "
                         f"violations {o['violations']}")
        lines.append("")
    open(path, "w", encoding="utf-8").write("\n".join(lines))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["A", "B"])
    ap.add_argument("--parts", nargs="+", default=["consistency", "lipschitz", "oscillation"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--from-csv", action="store_true",
                    help="do not recompute; rebuild summaries and figures from the CSV files")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    buildings, nfz, frame = load_map()
    verts = corner_vertices(buildings)
    if a.quick:
        verts = verts.groupby("building").head(1).reset_index(drop=True)
    verts.to_csv(os.path.join(OUT, "points.csv"), index_label="vertex")
    print(f"{len(buildings)} buildings, {len(verts)} points x*, workers {a.workers}")
    summaries = []
    for setting in a.settings:
        t0 = time.time()
        env, R = make_setting(setting, buildings, nfz, frame)
        od = os.path.join(OUT, setting)
        os.makedirs(od, exist_ok=True)
        pts = points_for_setting(setting, verts, env)
        if not a.from_csv:
            pts.to_csv(os.path.join(od, "points.csv"), index_label="vertex")
        print(f"[{setting}] {len(pts)} points x*")
        items = [(int(i), float(r.x), float(r.y)) for i, r in pts.iterrows()]
        cons = lip = osc = pd.DataFrame()
        if a.from_csv:
            rd = lambda nm: (pd.read_csv(os.path.join(od, nm)) if os.path.isfile(os.path.join(od, nm))
                             else pd.DataFrame())
            cons, lip, osc = rd("consistency.csv"), rd("lipschitz.csv"), rd("oscillation.csv")
            a_parts = []
        else:
            a_parts = a.parts
        if "consistency" in a_parts:
            cons = run_pool(job_consistency, items, setting, a.quick, a.workers)
            cons.to_csv(os.path.join(od, "consistency.csv"), index=False)
            print(f"[{setting}] consistency {len(cons)} rows, {time.time() - t0:.0f} s")
        if "lipschitz" in a_parts:
            lip = run_pool(job_lipschitz, items, setting, a.quick, a.workers)
            lip.to_csv(os.path.join(od, "lipschitz.csv"), index=False)
            print(f"[{setting}] lipschitz {len(lip)} rows, {time.time() - t0:.0f} s")
        if "oscillation" in a_parts:
            osc_items = items if not a.quick else items[:4]
            osc = run_pool(job_oscillation, osc_items, setting, a.quick, a.workers)
            osc.to_csv(os.path.join(od, "oscillation.csv"), index=False)
            print(f"[{setting}] oscillation {len(osc)} rows, {time.time() - t0:.0f} s")
        if len(cons) and len(lip):
            figures(setting, od, cons, lip, pts, env, R)
            S = summarise(setting, cons, lip, osc, R)
            summaries.append(S)
            json.dump(S, open(os.path.join(od, "summary.json"), "w"), indent=2)
    if summaries:
        latex_numbers(summaries, os.path.join(OUT, "example51_numbers.tex"))
        print(open(os.path.join(OUT, "example51_numbers.tex"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
