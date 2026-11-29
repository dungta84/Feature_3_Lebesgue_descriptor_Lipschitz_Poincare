# -*- coding: utf-8 -*-
# Copyright (c) 2026 Phan Thanh An and Tran Anh Dung
# Institute of Mathematical and Computational Sciences (IMACS)
# Released under the MIT License (see LICENSE).
"""Checks of features3/descriptor.py against the closed forms of the manuscript.

Run: python -m pytest -q tests
"""
import math
import os
import sys

import numpy as np
from shapely.geometry import box

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features3.descriptor import (Environment, Partition, discrete_descriptor, exact_descriptor,  # noqa: E402
                                  weight_gauss, weight_gauss_unit_exp, weight_one)

QUARTER = Partition((1.0,), 4)          # sector 0 = first quadrant, R = 1
OMEGA = box(-2, -2, 2, 2)


def test_example_constant_weight():
    """Example 'polar computation, constant f': w_1 = pi/4."""
    W = exact_descriptor(Environment(OMEGA), QUARTER, (0, 0), weight_one())
    assert abs(W[0] - math.pi / 4) < 1e-5          # chord error of the arc only


def test_example_gaussian_weight():
    """Example 'non-constant f = exp(-|x|^2)': w_1 = pi/4 (1 - e^-1)."""
    W = exact_descriptor(Environment(OMEGA), QUARTER, (0, 0), weight_gauss_unit_exp())
    assert abs(W[0] - math.pi / 4 * (1 - math.exp(-1))) < 1e-5


def test_example_obstacle():
    """Example with the obstacle [0.5, 1.5] x [-1.5, 0.5].

    For theta in [0, pi/4] the ray meets the left side x = 0.5 at r = 0.5/cos(theta);
    for theta in (pi/4, pi/2] it passes above the obstacle (at x = 0.5, y > 0.5), so the
    radial limit is R = 1. Hence w_1 = int_0^{pi/4} 0.125/cos^2 + int_{pi/4}^{pi/2} 1/2
    = 1/8 + pi/8.
    """
    env = Environment(OMEGA, [box(0.5, -1.5, 1.5, 0.5)])
    W = exact_descriptor(env, QUARTER, (0, 0), weight_one())
    assert abs(W[0] - (0.125 + math.pi / 8)) < 1e-5
    # fourth quadrant: quarter disk minus the part x >= 0.5
    seg = (math.acos(0.5) - 0.5 * math.sqrt(0.75)) / 2
    assert abs(W[3] - (math.pi / 4 - seg)) < 1e-5


def test_discrete_converges_linearly():
    env = Environment(OMEGA, [box(0.5, -1.5, 1.5, 0.5)])
    W = exact_descriptor(env, QUARTER, (0, 0), weight_one())
    rng = np.random.default_rng(0)
    errs = []
    for h in (0.2, 0.1, 0.05, 0.025):
        e = [np.abs(discrete_descriptor(env, QUARTER, (0, 0), weight_one(), h,
                                        offset=tuple(rng.random(2)))[0] - W).sum() for _ in range(6)]
        errs.append(np.mean(e))
    slope = np.polyfit(np.log([0.2, 0.1, 0.05, 0.025]), np.log(errs), 1)[0]
    assert 0.6 < slope < 1.6


def test_partition_covers_disk():
    part = Partition.uniform(3.0, 3, 3)
    area = sum(u.area for u in part.cells((1.0, 2.0)))
    assert abs(area - math.pi * 9) / (math.pi * 9) < 1e-4
    W, _ = discrete_descriptor(Environment(box(-10, -10, 10, 10)), part, (1.0, 2.0), weight_one(), 0.1)
    assert abs(W.sum() - area) < 1e-8


def test_lipschitz_bound_on_simple_scene():
    env = Environment(box(-5, -5, 5, 5), [box(1, -1, 2, 1)])
    part = Partition.uniform(3.0, 2, 3)
    w = weight_gauss(1.5)
    W0, E0, _ = exact_descriptor(env, part, (0, 0), w, return_sets=True)
    for d in (0.05, 0.1, 0.2):
        W1, E1, _ = exact_descriptor(env, part, (0, d), w, return_sets=True)
        M = max(a.symmetric_difference(b).area for a, b in zip(E0, E1)) / d
        K = max(max(e.area for e in E0), max(e.area for e in E1))
        bound = math.sqrt(part.N) * (w.lip * K + w.sup * M)
        assert np.linalg.norm(W1 - W0) / d <= bound
