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
