# Lebesgue integral shape descriptors: Lipschitz stability and Poincaré inequalities (Feature 3)

Code and data for Example 5.1 of the manuscript

> Pham Thanh Huu, Phan Thanh An, Anh-Dũng Tran, Duong Xuan Vinh, Quan Van On,
> *Lebesgue Integral Shape Descriptors: Lipschitz Stability and Poincaré Inequalities with
> Applications to UAV Localization*, preprint, 2026.
> PDF: [`paper/Feature3_Lebesgue_descriptor_Lipschitz_Poincare_preprint.pdf`](paper/Feature3_Lebesgue_descriptor_Lipschitz_Poincare_preprint.pdf)

The code is built on that of Feature 1 (Examples 4.2–4.3 of *Lebesgue Integral-based Shape
Vector Descriptors with Applications to GPS-Denied UAV Localization*, preprint PDF
<https://github.com/dungta84/Feature_1_3_UAV_nonGPS_with_nonfly_zone/blob/main/paper/Feature1_Lebesgue_shape_vector_descriptors_preprint.pdf>,
code <https://github.com/dungta84/Feature_1_3_UAV_nonGPS_with_nonfly_zone>; see
`README_feature1.md`): same reference map, building extraction (HSV threshold, COCH polygons),
scale (2.445496 px/m) and no-fly zone.

## Quick start

1. `pip install -r requirements.txt` (Python 3.10+, shapely 2.0+)
2. `python run_example51.py` (on Windows: `run_example51.bat`; about 30 min on 2 CPU cores).
   Results go to `results_example51/`, the log to `results_example51/run_log.txt`.
   `python run_example51.py --quick` is a short test (12 points, coarser grids).
3. `python -m pytest -q tests` checks the descriptor against the closed forms of the
   polar-computation examples of the manuscript (w₁ = π/4 without obstacle and
   w₁ = 1/8 + π/8 with the rectangular obstacle).
4. `python analyse_example51_B.py`, `python analyse_example51_poincare.py`,
   `python analyse_example51_poincare_refine.py`, `python plot_example51_setup.py`
   produce the occlusion table, the Poincaré checks and Figure 1.

## What is computed

`features3/descriptor.py`

* `Partition`: n rings × 2^k sectors of B(0, R).
* `Environment(omega, obstacles)`: Ω and polygonal obstacles. The visible set V(x*) is exact:
  a point is hidden iff it lies in an obstacle or in the shadow of an obstacle edge seen
  from x*.
* `exact_descriptor`: wᵢ = ∫ f(x − x*) over V(x*) ∩ Uᵢ(x*) (polygon area for f ≡ 1,
  degree-8 triangle quadrature otherwise).
* `discrete_descriptor`: the discrete descriptor Wʰ (square cells of diameter h clipped to each
  Uᵢ(x*), centroid sample points, optional random grid offset).

`run_example51.py` computes two settings on the Gia Dinh Park reference map
(Ω_b = union of the 12 building polygons, obstacle = the no-fly zone):

| setting | points x* | R |
|---|---|---|
| A | four extreme COCH vertices per building (48 points) | 5.83 m |
| B | the vertex of building 11 closest to the no-fly zone (12.7 m) | 250 m |

The manuscript reports setting A at one vertex only, the south-east corner of building 3:
`vertex == 9` in `results_example51/points.csv` and in `results_example51/A/*.csv`, and
`i == 9` in `results_example51/poincare_refine.csv`. In setting B the disk reaches buildings
behind the no-fly zone; they are not in V(x*).

In the manuscript Ω = Ω_b ∪ 𝒪, so that 𝒪 ⊂ Ω; the code passes the buildings only, which gives
the same V(x*) and W (buildings and zone are disjoint, and no interior point of the zone is
visible). Partitions (n, k) = (3, 3) and (5, 5), i.e. N = 24 and 160. Weights f ≡ 1 and a
Gaussian weight; the manuscript reports f ≡ 1 only.

| file (per setting) | content | used in the manuscript |
|---|---|---|
| `lipschitz.csv` | ‖W(y) − W(x*)‖ / δ for y = x* + δu, δ = 0.01 … 0.5 m, 16 directions; m(Eᵢ(y) △ Eᵢ(x*)) / δ | Table 1, part (i) and (iii) of Example 5.1 |
| `oscillation.csv` | sup ‖W − W̄‖ on Ω′ = B(x*, 0.5 m) ∩ Ω against diam(Ω′) L_Ω′ | part (ii) |
| `poincare.csv`, `../poincare_refine.csv` | ‖W − W̄‖_{L²} / ‖∇W‖_{L²} on grids of step 0.05, 0.025, 0.0125 m against the Payne–Weinberger constant diam(Ω′)/π | part (ii) |
| `B/radius_table.csv`, `B/occlusion.json` | hidden building area against R; W(x*) with and without the no-fly zone | Table 2, part (iv) |
| `consistency.csv` | ‖Wʰ(x*) − W(x*)‖₁ for h = R/8 … R/128 (B: R/512), with the bound of the consistency theorem | not reported |
| `summary.json` | medians over the points of each setting | — |

All numbers: `results_example51/example51_numbers.tex`; figures:
`results_example51/figures/example51_setup.pdf` (Figure 1) and
`results_example51/<setting>/figures/visibility.pdf`.

## Contact and license

Prof. Phan Thanh An <thanhan@hcmut.edu.vn>, Anh-Dũng Tran <tadung.sdh231@hcmut.edu.vn>,
Institute of Mathematical and Computational Sciences (IMACS), Ho Chi Minh City University of
Technology. MIT License (see `LICENSE`).
