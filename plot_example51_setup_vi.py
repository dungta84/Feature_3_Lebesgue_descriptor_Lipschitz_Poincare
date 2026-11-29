# -*- coding: utf-8 -*-
# Copyright (c) 2026 Phan Thanh An and Tran Anh Dung
# Institute of Mathematical and Computational Sciences (IMACS)
# Released under the MIT License (see LICENSE).
"""Set-up figure of Example 5.1 (three panels).

  (a) reference map: building polygons (COCH), no-fly zone, the points x* of
      setting A (one vertex of building 3), the disk B(x*, R) of setting A at a vertex of building 3,
      and the point x* of setting B (vertex of building 11 next to the no-fly
      zone) with its disk (R = 250 m) and the shadow of the no-fly zone seen
      from it,
  (b) setting A at the vertex of building 3: Omega = buildings (light grey), the
      cells U_i (n = k = 3) and the sets E_i = V(x*) cap U_i(x*) coloured by w_i (f = 1),
  (c) setting B: same Omega and O; the parts of the buildings hidden by the
      no-fly zone (red) are not in V(x*). Each panel has its own colour bar.
Output: results_example51/figures/example51_setup.pdf and .png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from shapely.geometry import Point

import run_example51 as E
from features3.descriptor import Partition, exact_descriptor, weight_one

OUT = os.path.join(E.OUT, "figures")
CORNER = (3, "SE")          # building id, corner of setting A, panel (b)


def fill(ax, g, **kw):
    for gg in getattr(g, "geoms", [g]):
        if gg.geom_type == "Polygon" and not gg.is_empty:
            ax.fill(*gg.exterior.xy, **kw)
            for hole in gg.interiors:
                ax.fill(*hole.xy, color="white", lw=0)


def outline(ax, g, **kw):
    for gg in getattr(g, "geoms", [g]):
        if gg.geom_type == "Polygon":
            ax.plot(*gg.exterior.xy, **kw)


def cell_panel(ax, env, R, center, title, show_hidden=False):
    part = Partition.uniform(R, 3, 3)
    W, Es, _ = exact_descriptor(env, part, center, weight_one(), return_sets=True)
    win = Point(center).buffer(1.25 * R)
    norm = Normalize(0, max(W.max(), 1e-9))
    cmap = plt.get_cmap("Blues")
    fill(ax, env.omega.intersection(win), color="0.85", lw=0)          # Omega = buildings
    for z in env.obstacles:                                             # O = no-fly zone
        zz = z.intersection(win)
        fill(ax, zz, facecolor="#f4c7c3", edgecolor="#cb181d", hatch="////", lw=0)
        outline(ax, zz, color="#cb181d", lw=1.0)
    if show_hidden:                                                     # Omega in the disk, not visible
        disk = Point(center).buffer(R, 256)
        fill(ax, env.omega.intersection(disk).difference(env.visible(center, R)), color="#e6550d", lw=0)
    for w, e in zip(W, Es):
        fill(ax, e, color=cmap(0.15 + 0.8 * norm(w)), lw=0)
    for u in part.cells(center):
        ax.plot(*u.exterior.xy, color="#08306b", lw=0.5)
    ax.plot(*center, "*", color="#d94801" if show_hidden else "r", ms=11, zorder=5, mec="k", mew=0.5)
    ax.annotate("$x^*$", center, xytext=(6, 6), textcoords="offset points", color="r")
    ax.set_aspect("equal")
    ax.set_xlim(center[0] - 1.15 * R, center[0] + 1.15 * R)
    ax.set_ylim(center[1] + 1.15 * R, center[1] - 1.15 * R)
    ax.set_xlabel("x (m)")
    ax.set_title(title, fontsize=10)
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("$w_i(x^*)$ (m$^2$), $f\\equiv1$", fontsize=8)
    return W


def main():
    os.makedirs(OUT, exist_ok=True)
    buildings, nfz, frame = E.load_map()
    envA, RA = E.make_setting("A", buildings, nfz, frame)
    envB, RB = E.make_setting("B", buildings, nfz, frame)
    pA = pd.read_csv(os.path.join(E.OUT, "points.csv"))
    pB = pd.read_csv(os.path.join(E.OUT, "B", "points.csv"))
    a = pA[(pA.building == CORNER[0]) & (pA.corner == CORNER[1])].iloc[0]
    b = pB.iloc[0]                    # setting B has one point

    fig = plt.figure(figsize=(11, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 1])
    ax = fig.add_subplot(gs[0])
    img = plt.imread(E.REFERENCE_IMAGE)
    s = 1.0 / E.PX_PER_METER
    ax.imshow(img, extent=(0, img.shape[1] * s, img.shape[0] * s, 0),
              cmap="gray" if img.ndim == 2 else None, alpha=0.55)
    for k, p in enumerate(buildings, start=1):
        outline(ax, p, color="#2171b5", lw=1.0)
        c = p.representative_point()
        ax.text(c.x, c.y, str(k), fontsize=7, ha="center", va="center", color="#08306b")
    for z in nfz:
        fill(ax, z, facecolor="none", edgecolor="#cb181d", hatch="////", lw=1.0)
        outline(ax, z, color="#cb181d", lw=1.0)
    ax.plot(a.x, a.y, "o", ms=5, color="#08519c", mec="k", mew=0.5, label="thiết lập A: $x^*$ (tòa nhà 3)")
    shadow = envB.hidden((b.x, b.y), RB).difference(nfz[0]).intersection(frame)
    fill(ax, shadow, color="#e6550d", alpha=0.25, lw=0)
    ax.plot([], [], "s", color="#e6550d", alpha=0.4, ms=7, label="bóng của vùng cấm bay nhìn từ $x^*$ (B)")
    ax.add_patch(Circle((a.x, a.y), RA, fill=False, ec="#08519c", lw=1.2, ls="-"))
    ax.add_patch(Circle((b.x, b.y), RB, fill=False, ec="#d94801", lw=1.2, ls="--"))
    ax.plot(b.x, b.y, "*", color="#d94801", ms=10, mec="k", mew=0.5, label="thiết lập B: $x^*$ (tòa nhà 11)")
    ax.plot([], [], color="#cb181d", lw=1, label="vùng cấm bay")
    ax.plot([], [], color="#08519c", lw=1.2, label=f"$B(x^*,R)$, A: $R={RA:.2f}$ m")
    ax.plot([], [], color="#d94801", lw=1.2, ls="--", label=f"$B(x^*,R)$, B: $R={RB:.0f}$ m")
    ax.set_xlim(0, img.shape[1] * s)
    ax.set_ylim(img.shape[0] * s, 0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("(a) bản đồ, tòa nhà 1–12, các điểm $x^*$", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    WA = cell_panel(fig.add_subplot(gs[1]), envA, RA, (a.x, a.y),
                    "(b) thiết lập A, tòa nhà 3")
    WB = cell_panel(fig.add_subplot(gs[2]), envB, RB, (b.x, b.y),
                    f"(c) thiết lập B, tòa nhà 11, $R={RB:.0f}$ m", show_hidden=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "example51_setup_vi.pdf"))
    fig.savefig(os.path.join(OUT, "example51_setup_vi.png"), dpi=170)
    print("A:", CORNER, (round(a.x, 2), round(a.y, 2)), " B: building", int(b.building), (round(b.x, 2), round(b.y, 2)))
    print("|W_A|_1 =", round(WA.sum(), 2), " nonzero", int((WA > 1e-9).sum()), "/", len(WA))
    print("|W_B|_1 =", round(WB.sum(), 2), " nonzero", int((WB > 1e-9).sum()), "/", len(WB))
    print(os.path.join(OUT, "example51_setup_vi.pdf"))


if __name__ == "__main__":
    sys.exit(main())
