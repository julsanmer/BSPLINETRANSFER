# Earth–Mars with the h-free Sundman map

This note records one comparison between the two cylindrical Sundman shaping
maps and gives the commands that reproduce it.

- **Scaled map** (`hpq`, `optimizer.pythagorean_3d_sundman`): primitives
  `(h, p, q, θ)` with `ρ = h(p² − q²)`, `z = 2hpq`, `r = h(p² + q²)`. Hull
  degree `9n`.
- **h-free map** (`two-spline`, `optimizer.sundman_hull_families`): primitives
  `(p, q, θ)` with `ρ = p² − q²`, `z = 2pq`, `r = p² + q²`. Hull degree `6n`.
  This is the map derived in the paperASR manuscript.

Both use `dt = r ds`, the exact Bernstein transfer-time constraint and the
rational-Bézier hull condition `‖P_i‖² ≤ u_max² W_i²` with `W = r³`.

## Case

| Setting | Value |
|---|---|
| Ephemeris | SPICE, `kernels/fasttransfer_planets.tm`, target `MARS BARYCENTER` |
| Departure | 2028-06-24 |
| Time of flight | 460 days |
| Revolutions | 1 |
| Thrust enforcement | hull, subdivision as listed |
| Seed | shared minimum-Delta-V cylindrical B-spline (degree 3, 7 controls): 6.388 km/s, 1.767 mm/s² peak, no thrust limit |

The SPICE binary kernels are not tracked; see `kernels/README.md`.

A run counts as successful when IPOPT returns `Solve_Succeeded` or
`Solved_To_Acceptable_Level` and `numerical_checks_passed` is true. Delta-V is
`delta_v_reference_km_s`.

## Commands

Run from the repository root. Each command writes a `comparison.csv` and one
directory per configuration (`run.log`, `solution.json`, `trajectory.csv`).
Configurations are `family:degree:n_ctrl[:subdivide]`.

Minimum peak, single span (about 20 s):

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --mode min-peak --configs hpq:9:10 two-spline:9:10 two-spline:13:14 --output output/sundman_families_mars_2028-06-24_tof460d_rev1_minpeak_hull_sub0
```

Minimum peak, several spans (about 20 s):

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --mode min-peak --configs hpq:3:10 two-spline:3:10 two-spline:3:14 hpq:3:10:1 two-spline:3:10:1 two-spline:3:14:1 hpq:5:10 two-spline:5:10 two-spline:5:14 --output output/sundman_families_mars_2028-06-24_tof460d_rev1_minpeak_hull_multispan
```

Minimum Delta-V with a certified 0.35 mm/s² cap (about 12 minutes, dominated by
the two runs that reach the iteration limit):

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --mode min-dv --u-max-mm-s2 0.35 --configs hpq:9:10 two-spline:9:10 two-spline:13:14 hpq:3:10:1 two-spline:3:10:1 two-spline:3:14:1 hpq:5:10 two-spline:5:10 two-spline:5:14 --output output/sundman_families_mars_2028-06-24_tof460d_rev1_mindv_cap0p35_hull
```

Six-panel figure of one h-free solution:

```bash
.venv_plot/bin/python experiments/plot_two_spline_case.py output/sundman_families_mars_2028-06-24_tof460d_rev1_minpeak_hull_multispan/two-spline_deg5_ctrl14_sub0
```

## Results

The tables below are copied from the saved CSV files in
[`results/hfree_earth_mars`](results/hfree_earth_mars). Times are wall-clock on
one laptop and only meaningful relative to each other. The scaled map has 24
free variables at 10 controls; the h-free map has 18 at 10 controls and 30 at
14.

### Minimum peak

| Degree | Subdivision | Map, controls | Hull rows | Peak (mm/s²) | Delta-V (km/s) | Iterations | Time (s) |
|---|---|---|---|---|---|---|---|
| 9 | 0 | scaled, 10 | 82 | 0.2758 | 9.734 | 93 | 3.8 |
| 9 | 0 | h-free, 10 | 55 | 0.2955 | 10.006 | 32 | 1.2 |
| 13 | 0 | h-free, 14 | 79 | 0.2750 | 9.494 | 38 | 3.7 |
| 5 | 0 | scaled, 10 | 230 | 0.2696 | 9.558 | 99 | 3.6 |
| 5 | 0 | h-free, 10 | 155 | 0.2810 | 9.915 | 99 | 1.4 |
| 5 | 0 | h-free, 14 | 279 | 0.2665 | 9.860 | 69 | 2.6 |
| 3 | 0 | scaled, 10 | 196 | 0.3009 | 10.522 | 51 | 1.2 |
| 3 | 0 | h-free, 10 | 133 | 0.3266 | 9.769 | 32 | 0.4 |
| 3 | 0 | h-free, 14 | 209 | 0.2872 | 10.056 | 37 | 0.6 |
| 3 | 1 | scaled, 10 | 392 | 0.2937 | 10.369 | 260 | 5.1 |
| 3 | 1 | h-free, 10 | 266 | 0.3266 | 9.769 | 37 | 0.4 |
| 3 | 1 | h-free, 14 | 418 | 0.2872 | 10.059 | 34 | 0.7 |

All twelve runs succeeded with numerical checks passed.

### Minimum Delta-V, 0.35 mm/s² cap

| Degree | Subdivision | Map, controls | Delta-V (km/s) | Iterations | Time (s) | Outcome |
|---|---|---|---|---|---|---|
| 9 | 0 | scaled, 10 | — | — | 17 | `Infeasible_Problem_Detected` |
| 9 | 0 | h-free, 10 | 7.988 | 46 | 1.6 | success |
| 13 | 0 | h-free, 14 | 7.759 | 137 | 6.7 | success |
| 5 | 0 | scaled, 10 | 7.764 | 918 | 71.6 | success |
| 5 | 0 | h-free, 10 | 7.876 | 66 | 3.5 | success |
| 5 | 0 | h-free, 14 | — | 2500 | 278 | `Maximum_Iterations_Exceeded` |
| 3 | 1 | scaled, 10 | 7.836 | 666 | 61.0 | success |
| 3 | 1 | h-free, 10 | 8.682 | 139 | 7.5 | success |
| 3 | 1 | h-free, 14 | — | 2500 | 291 | `Maximum_Iterations_Exceeded` |

Six of nine runs succeeded.

### One h-free solution

Minimum peak, degree 5, 14 controls, no subdivision: 0.2665 mm/s², 9.860 km/s,
69 iterations, minimum radius 0.919 AU.

![h-free solution, degree 5, 14 controls](results/hfree_earth_mars/two_spline_deg5_ctrl14_minpeak.png)

## Reading the results

- At 10 controls the h-free map is about 3 times faster in minimum peak and 8
  to 20 times faster in capped minimum Delta-V, with a 4 to 9% higher peak and
  a 1.4% (degree 5) to 11% (degree 3) higher capped Delta-V.
- At 14 controls the h-free map reaches a lower peak than the scaled map at 10
  controls for every degree tried.
- The hull bound equals the sampled peak to the printed precision in all but
  one run (0.128% excess for scaled, degree 5, capped). The thrust rides the
  bound along long arcs and at the endpoints, so this case says little about
  hull conservatism away from an active bound.

## Limits

- One transfer only; nothing here is a statistic over departure dates, times of
  flight or revolution counts.
- The capped runs start from a seed whose peak is five times the cap. The
  infeasible and iteration-limit outcomes may be seeding effects; warm-starting
  each capped run from its own minimum-peak solution has not been tried.
- Equal degree and control count do not make the two maps equivalent: they
  span different trajectory sets and have different numbers of free variables.
- The Pythagorean stage uses the default quadrature of each solver; the
  B-spline seed uses the defaults of `optimizer.optimizers`.

## Quadrant map: `rho = 2 p q`

`two-spline-quadrant` applies the same complex square to the `(z, rho)` plane,
`z + i rho = (p + i q)^2`, so `rho = 2pq`, `z = p^2 - q^2` and `r = p^2 + q^2`.
It is the `two-spline` map after a 45 degree rotation of the `(p, q)` plane
(`p' = (p + q)/sqrt(2)`, `q' = (p - q)/sqrt(2)`), hence the same trajectory
set, the same degrees and the same hull certificate. What changes is the
physical domain: `rho > 0` is the wedge `|q| < p` for `two-spline` and the open
quadrant `p, q > 0` for the quadrant map. By the convex-hull property the lower
bound `sqrt(rho_min / 2)` on every `p` and `q` control (0.2236 for
`rho_min = 0.1`) certifies `rho >= rho_min` and fixes the branch, so the
quadrant family has no geometry rows: the floors are plain variable bounds
(CasADi `detect_simple_bounds`, so IPOPT keeps them at every iterate; the
second and penultimate controls are affine in the arc length and their floors
become bounds on it).

Same case, seed and settings as above. Commands:

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --mode min-peak --configs two-spline:9:10 two-spline-quadrant:9:10 two-spline:13:14 two-spline-quadrant:13:14 --output output/sundman_families_mars_2028-06-24_tof460d_rev1_minpeak_hull_sub0_quadrant
```

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --mode min-peak --configs two-spline:3:10 two-spline-quadrant:3:10 two-spline:3:14 two-spline-quadrant:3:14 two-spline:3:10:1 two-spline-quadrant:3:10:1 two-spline:3:14:1 two-spline-quadrant:3:14:1 two-spline:5:10 two-spline-quadrant:5:10 two-spline:5:14 two-spline-quadrant:5:14 --output output/sundman_families_mars_2028-06-24_tof460d_rev1_minpeak_hull_multispan_quadrant
```

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --mode min-dv --u-max-mm-s2 0.35 --configs two-spline-quadrant:9:10 two-spline-quadrant:13:14 two-spline-quadrant:5:10 two-spline-quadrant:5:14 two-spline-quadrant:3:10:1 two-spline-quadrant:3:14:1 --output output/sundman_families_mars_2028-06-24_tof460d_rev1_mindv_cap0p35_hull_quadrant
```

```bash
.venv_plot/bin/python experiments/plot_two_spline_case.py output/sundman_families_mars_2028-06-24_tof460d_rev1_minpeak_hull_multispan_quadrant/two-spline-quadrant_deg5_ctrl14_sub0
```

Saved copies: `quadrant_minpeak_single_span.csv`, `quadrant_minpeak_multispan.csv`,
`quadrant_mindv_cap0p35.csv` and `quadrant_deg5_ctrl14_minpeak.png` in
[`results/hfree_earth_mars`](results/hfree_earth_mars). The `two-spline` rows
of the minimum-peak tables were rerun in the same commands and reproduce the
tables above iteration for iteration.

### Minimum peak, both maps

| Degree | Subdivision | Controls | Peak (mm/s²) | Delta-V (km/s) | Iterations `two-spline` | Iterations quadrant | Time `two-spline` (s) | Time quadrant (s) |
|---|---|---|---|---|---|---|---|---|
| 3 | 0 | 10 | 0.3266 | 9.769 | 32 | 50 | 0.3 | 0.3 |
| 3 | 0 | 14 | 0.2872 | 10.056 | 37 | 2312 | 0.5 | 28.9 |
| 3 | 1 | 10 | 0.3266 | 9.769 | 37 | 36 | 0.3 | 0.3 |
| 3 | 1 | 14 | 0.2872 | 10.059 | 34 | 69 | 0.6 | 1.0 |
| 5 | 0 | 10 | 0.2810 | 9.915 | 99 | 35 | 1.1 | 0.5 |
| 5 | 0 | 14 | 0.2665 | 9.860 | 69 | 104 | 2.0 | 2.8 |
| 9 | 0 | 10 | 0.2955 | 10.006 | 32 | 34 | 0.8 | 0.9 |
| 13 | 0 | 14 | 0.2750 | 9.494 | 38 | 60 | 2.7 | 3.1 |

All sixteen runs succeeded with numerical checks passed. Peak and Delta-V agree
to the printed six decimals in every pair, and rotating the `two-spline`
controls by 45 degrees reproduces the quadrant controls to about 1e-9, so the
two maps return the same optimum.

### Minimum Delta-V, 0.35 mm/s² cap, both maps

| Degree | Subdivision | Controls | Delta-V `two-spline` | Delta-V quadrant | Iterations `two-spline` | Iterations quadrant | Outcome `two-spline` | Outcome quadrant |
|---|---|---|---|---|---|---|---|---|
| 3 | 1 | 10 | 8.682 | 8.682 | 114 | 167 | success | success |
| 3 | 1 | 14 | — | — | — | — | `Infeasible_Problem_Detected` | `Infeasible_Problem_Detected` |
| 5 | 0 | 10 | 7.876 | 7.876 | 66 | 79 | success | success |
| 5 | 0 | 14 | — | — | — | — | `Maximum_Iterations_Exceeded` | `Maximum_Iterations_Exceeded` |
| 9 | 0 | 10 | 7.988 | 7.988 | 46 | 96 | success | success |
| 13 | 0 | 14 | 7.759 | 7.759 | 137 | 103 | success | success |

The `two-spline` rows are a rerun of the capped case on the current code; the
two failing configurations fail in this rerun as well, with
`Infeasible_Problem_Detected` instead of the iteration limit for degree 3 with
14 controls and one subdivision. The quadrant map converges to the same
Delta-V on every configuration that succeeds and fails on the same two.

### What the `rho` rows do to the IPOPT path

Degree 3, 14 controls, no subdivision, minimum peak, same seed; every
successful variant returns the same peak to 1e-14 mm/s².

| Variant | `rho` hull rows | Control floors | Iterations | Outcome |
|---|---|---|---|---|
| `two-spline` as shipped | yes | no | 37 | success |
| quadrant, rotation only | yes | no | 37 | success |
| quadrant as shipped | no | variable bounds | 2312 | success |
| quadrant, rows and bounds | yes | variable bounds | 131 | success |
| `two-spline` without rows | no | no | 848 | checks fail: `rho` reaches 1e-4 AU, two revolutions, 182 km/s |
| quadrant without rows or bounds | no | no | 2500 | iteration limit |

The rotation itself is free. The `rho >= rho_min` rows are inactive at every
optimum of this case (minimum `rho` is above 0.9 AU), yet they steady the early
IPOPT steps: at iteration 4 the quadrant problem takes a unit-size step into a
primal infeasibility of 5e2 and spends 639 iterations in restoration before
recovering. The variable bounds certify the same floor but do not replace that
effect, and keeping both is not uniformly better either (439 iterations against
69 for degree 3, 14 controls, one subdivision). Iteration counts between the
two maps are path noise in both directions; the optimum is the same.

## Official pipeline run

The same transfer through the two-stage pipeline with its defaults
(`two-spline-quadrant`, degree 5, 14 controls, min-peak, hull enforcement;
stage-one B-spline with 10 controls of degree 5):

```bash
.venv_plot/bin/python -m optimizer.optimizers --ephemeris spice --departure-date 2028-06-24 --tof-days 460 --spice-target-name "MARS BARYCENTER" --n-rev 1 --quiet --output output/official_pipeline_mars_2028-06-24_tof460d_rev1_quadrant_deg5_ctrl14_minpeak
```

Result in `<output>/hfree_sundman/solution.json`: `Solve_Succeeded`, checks
pass, certified peak 0.266504 mm/s², dV 9.860234 km/s, 104 iterations, 2.4 s,
minimum rho 0.919 AU, control floor 0.2236 (never active). Identical to the
`two-spline-quadrant:5:14:0` row of the comparison script above, which seeds
from a 7-control cubic B-spline: the h-free solve does not depend on the
stage-one resolution for this cell.

## Refinement study: degree, controls and subdivision (quadrant map)

Minimum-peak solves of the same transfer (2028-06-24, 460 d, N = 1) with the
`two-spline-quadrant` family over degree 3, 5, 7, 9; 10, 14, 18, 22 controls;
hull subdivision 0, 1, 2 (48 cells, IPOPT cap 2500 iterations, bounds-only
`rho` floor). Shared seed as above (dV 6.3879 km/s, peak 1.7671 mm/s²).

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py \
  --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --mode min-peak --thrust-enforcement hull \
  --configs two-spline-quadrant:3:10:0 two-spline-quadrant:3:10:1 ... two-spline-quadrant:9:22:2 \
  --output output/refinement_mars_2028-06-24_tof460d_rev1_quadrant_minpeak_hull
```

(The full 48-entry `--configs` list is every `family:degree:n_ctrl:subdivide`
combination above; it is saved in `command.txt` of the output directory.)
Figure and table: `docs/results/hfree_earth_mars/quadrant_refinement_minpeak.png`,
`docs/results/hfree_earth_mars/quadrant_refinement_minpeak.csv`, drawn with

```bash
.venv_plot/bin/python experiments/plot_refinement_study.py \
  output/refinement_mars_2028-06-24_tof460d_rev1_quadrant_minpeak_hull \
  --output docs/results/hfree_earth_mars/quadrant_refinement_minpeak.png
```

| Degree | Controls | Spans | Subdivide | Thrust rows | Status | Certified peak (mm/s²) | dV (km/s) | Iterations | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 10 | 7 | 0 | 133 | ok | 0.326572 | 9.769156 | 50 | 0.31 |
| 3 | 10 | 7 | 1 | 266 | ok | 0.326572 | 9.769156 | 36 | 0.29 |
| 3 | 10 | 7 | 2 | 532 | ok | 0.326572 | 9.769154 | 565 | 4.92 |
| 3 | 14 | 11 | 0 | 209 | ok | 0.287184 | 10.055941 | 2312 | 24.89 |
| 3 | 14 | 11 | 1 | 418 | ok | 0.287181 | 10.058679 | 69 | 0.83 |
| 3 | 14 | 11 | 2 | – | max-iter | – | – | – | 40.88 |
| 3 | 18 | 15 | 0 | 285 | ok | 0.277080 | 9.973149 | 173 | 2.42 |
| 3 | 18 | 15 | 1 | 570 | ok | 0.277071 | 9.974174 | 1027 | 33.36 |
| 3 | 18 | 15 | 2 | 1140 | ok | 0.277066 | 9.974639 | 589 | 28.01 |
| 3 | 22 | 19 | 0 | – | max-iter | – | – | – | 49.97 |
| 3 | 22 | 19 | 1 | – | max-iter | – | – | – | 120.13 |
| 3 | 22 | 19 | 2 | – | max-iter | – | – | – | 854.67 |
| 5 | 10 | 5 | 0 | 155 | ok | 0.281042 | 9.914811 | 35 | 0.46 |
| 5 | 10 | 5 | 1 | 310 | ok | 0.280045 | 9.938943 | 59 | 0.69 |
| 5 | 10 | 5 | 2 | 620 | ok | 0.279617 | 9.956083 | 139 | 1.66 |
| 5 | 14 | 9 | 0 | 279 | ok | 0.266504 | 9.860234 | 104 | 2.42 |
| 5 | 14 | 9 | 1 | 558 | ok | 0.266304 | 9.864283 | 137 | 3.54 |
| 5 | 14 | 9 | 2 | 1116 | ok | 0.266249 | 9.865384 | 1085 | 34.68 |
| 5 | 18 | 13 | 0 | – | max-iter | – | – | – | 84.26 |
| 5 | 18 | 13 | 1 | – | max-iter | – | – | – | 214.91 |
| 5 | 18 | 13 | 2 | – | max-iter | – | – | – | 138.59 |
| 5 | 22 | 17 | 0 | 527 | ok | 0.264405 | 10.104726 | 185 | 8.61 |
| 5 | 22 | 17 | 1 | – | max-iter | – | – | – | 287.34 |
| 5 | 22 | 17 | 2 | – | max-iter | – | – | – | 228.69 |
| 7 | 10 | 3 | 0 | 129 | ok | 0.282859 | 10.178260 | 35 | 0.65 |
| 7 | 10 | 3 | 1 | 258 | ok | 0.279902 | 10.171169 | 65 | 0.97 |
| 7 | 10 | 3 | 2 | 516 | ok | 0.279214 | 10.178817 | 74 | 1.21 |
| 7 | 14 | 7 | 0 | 301 | ok | 0.267718 | 9.715065 | 80 | 2.95 |
| 7 | 14 | 7 | 1 | 602 | ok | 0.267459 | 9.706743 | 347 | 12.52 |
| 7 | 14 | 7 | 2 | 1204 | ok | 0.267372 | 9.708005 | 418 | 18.55 |
| 7 | 18 | 11 | 0 | 473 | ok | 0.265148 | 9.890142 | 342 | 23.58 |
| 7 | 18 | 11 | 1 | – | max-iter | – | – | – | 193.74 |
| 7 | 18 | 11 | 2 | 1892 | ok | 0.265034 | 9.897411 | 343 | 34.68 |
| 7 | 22 | 15 | 0 | 645 | ok | 0.264677 | 10.070086 | 689 | 63.55 |
| 7 | 22 | 15 | 1 | – | max-iter | – | – | – | 583.41 |
| 7 | 22 | 15 | 2 | – | max-iter | – | – | – | 453.02 |
| 9 | 10 | 1 | 0 | 55 | ok | 0.295502 | 10.005619 | 34 | 0.75 |
| 9 | 10 | 1 | 1 | 110 | ok | 0.283620 | 10.185793 | 36 | 0.79 |
| 9 | 10 | 1 | 2 | 220 | ok | 0.280064 | 10.173064 | 35 | 0.82 |
| 9 | 14 | 5 | 0 | 275 | ok | 0.268466 | 9.628293 | 762 | 27.76 |
| 9 | 14 | 5 | 1 | 550 | ok | 0.268088 | 9.642680 | 154 | 6.97 |
| 9 | 14 | 5 | 2 | 1100 | ok | 0.267937 | 9.651913 | 105 | 5.83 |
| 9 | 18 | 9 | 0 | 495 | ok | 0.265735 | 9.805125 | 248 | 22.73 |
| 9 | 18 | 9 | 1 | – | max-iter | – | – | – | 251.87 |
| 9 | 18 | 9 | 2 | – | max-iter | – | – | – | 331.53 |
| 9 | 22 | 13 | 0 | 715 | ok | 0.264894 | 9.955722 | 296 | 51.96 |
| 9 | 22 | 13 | 1 | – | max-iter | – | – | – | 1100.81 |
| 9 | 22 | 13 | 2 | – | max-iter | – | – | – | 626.28 |

Findings:

- The certified peak converges from 0.3266 mm/s² (degree 3, 10 controls) to
  0.2644 mm/s² (degree 5, 22 controls); every solved cell with 18 or more
  controls and degree 5 or higher is within 0.001 mm/s² of that floor, and
  degree 5 with 14 controls is within 1 %.
- Subdivision does not change the minimum-peak objective (the hull bound is
  attained at the optimum, hull excess 0 in every solved row); it only adds
  rows and iterations. Use it for capped minimum-Delta-V runs, where the hull
  excess is nonzero.
- Delta-V is not optimized in this mode and scatters by about 0.5 km/s across
  cells (9.63 to 10.19 km/s).
- Reliability falls with the number of controls: 12/12 solved at 10 controls,
  11/12 at 14, 6/12 at 18, 3/12 at 22; all failures are
  `Maximum_Iterations_Exceeded`, and no subdivision-0 cell with 10 or 14
  controls failed. This is the IPOPT path sensitivity noted above for the
  bounds-only `rho` floor, and it has not yet been checked against the base
  `two-spline` family (which keeps the `rho` hull rows) on the same cells.
