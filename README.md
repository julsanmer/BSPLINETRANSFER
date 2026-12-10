# BSPLINETRANSFER

BSPLINETRANSFER is a shape-based low-thrust rendezvous toolbox. Its official
solver is the **h-free Sundman shaping** method: a cylindrical trajectory is
shaped with two Bezier/B-spline primitives `(p, q)` and the longitude `theta`
in the Sundman variable `dt = R ds`, and the thrust-acceleration bound is
certified everywhere along the transfer by a rational-Bezier convex-hull
condition instead of being checked at nodes. The repository also keeps the
three stages that led to it, used as seeds and references: the cylindrical
B-spline minimum-Delta-V solver and the Gondelach hodographic benchmark from
*B-spline shaping for low-thrust interplanetary rendezvous*, the Levi-Civita
Pythagorean solver in physical time, and the h-based `(h, p, q, theta)`
Sundman solver.

![Graphical abstract for B-spline shaping for low-thrust interplanetary rendezvous](docs/graphical_abstract.png)

## Official solver: h-free Sundman shaping

`optimizer/optimizers.py` is the two-stage pipeline. Stage one solves the
minimum-Delta-V cylindrical B-spline; stage two reparametrizes it with
`dt = R ds`, fits the h-free primitives to it, and solves the Sundman shaping
problem with the hull-certified thrust bound. The default family is the
quadrant map `z + i rho = (p + i q)^2`, so `rho = 2 p q`, `z = p^2 - q^2`,
`R = p^2 + q^2`: the physical half-plane `rho > 0` is the open quadrant
`p, q > 0`, and a lower bound `sqrt(rho_min / 2)` on every `p` and `q` control
certifies `rho >= rho_min` by the convex-hull property with no extra
constraint rows. Default parameterization is degree 5 with 14 controls (see
the refinement study in [`docs/hfree_earth_mars.md`](docs/hfree_earth_mars.md)).

Earth-Mars, SPICE ephemeris (download the kernels first, see
[`kernels/README.md`](kernels/README.md)):

```bash
python -m optimizer.optimizers --ephemeris spice --departure-date 2028-06-24 --tof-days 460 --spice-target-name "MARS BARYCENTER" --n-rev 1 --quiet
```

Earth-Dionysus, same pipeline with the asteroid meta-kernel:

```bash
python -m optimizer.optimizers --ephemeris spice --departure-date 2031-01-02 --tof-days 1500 --spice-meta-kernel kernels/fasttransfer_dionysus.tm --spice-target-name DIONYSUS --n-rev 2 --quiet
```

Options: `--pythagorean-mode min-peak|min-dv|energy` (minimum certified peak
is the default; `min-dv` takes an optional cap through the second-stage
solver, `energy` caps at the B-spline peak), `--pythagorean-degree`,
`--pythagorean-n-ctrl`, `--subdivide` (hull refinement, useful in capped
minimum-Delta-V runs), `--thrust-enforcement hull|grid|none`, and
`--pythagorean-family two-spline-quadrant|two-spline|ks|hpq` to switch the
second stage to the base map `rho = p^2 - q^2`, the Kustaanheimo-Stiefel
family, or the earlier h-based solver. Add `--prepare-only` to stop after the
seed.

The output directory holds the B-spline stage (`bspline_delta_v_solution.npz`,
`pythagorean_sundman_seed.json`) and the second stage in `hfree_sundman/`
(`solution.json`, `trajectory.csv`). A run is a success when `status` is
`Solve_Succeeded` or `Solved_To_Acceptable_Level` and
`numerical_checks_passed` is true; compare `delta_v_reference_km_s`,
`required_peak_acceleration_mm_s2` and the hull bound, not IPOPT's objective.

The second stage can also be run on its own from a saved B-spline trajectory,
and several families can be compared from one shared seed:

```bash
python -m optimizer.sundman_hull_families --ephemeris spice --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --degree 5 --n-ctrl 14 --seed-trajectory output/bspline_to_hfree_sundman/bspline_delta_v_solution.npz --quiet
```

```bash
python experiments/compare_sundman_families.py --departure-date 2028-06-24 --tof-days 460 --n-rev 1 --mode min-peak --configs two-spline-quadrant:5:14 two-spline:5:14 hpq:5:14 --output output/sundman_families_mars_example
```

Plots: `experiments/plot_two_spline_case.py` (six-panel summary of one
solution), `experiments/plot_transfer_3d.py` (3D view with the body orbits),
`experiments/plot_refinement_study.py` (degree/controls/subdivision grids).
Reproduction guides with saved tables and figures:
[`docs/hfree_earth_mars.md`](docs/hfree_earth_mars.md) and
[`docs/hfree_dionysus.md`](docs/hfree_dionysus.md).

## Single-Transfer Notebook

[`notebooks/simple_mars_trajectory_examples.ipynb`](notebooks/simple_mars_trajectory_examples.ipynb)
solves one fixed Earth-to-Mars transfer with no departure-date or transfer-time
grid. It compares the high-order Gondelach hodographic method, a 10-control-point
quintic cylindrical B-spline, and a single-segment degree-nine Bézier
parametrization that also uses 10 control points, then plots each trajectory and
thrust-control history.

[`notebooks/mercury_quick_porkchop.ipynb`](notebooks/mercury_quick_porkchop.ipynb)
provides a fast Mercury porkchop demonstration. It evaluates a deliberately
coarse `10 x 10` departure/TOF grid over one Earth-Mercury synodic period and
compares the high-order hodographic, quintic B-spline, and degree-nine Bézier
solutions.

Both notebooks compare the shapes at an equal number of control points rather
than at an equal polynomial degree. A single Bézier segment satisfies
`n_ctrl = degree + 1`, so matching the 10-control-point B-spline requires degree
nine; matching its quintic degree instead would leave only two free control
points after the endpoint elimination and roughly doubles the resulting Delta V.
A Bézier curve also spans a single knot interval, so the composite
Gauss-Legendre objective quadrature places `quadrature_order` nodes over the
whole transfer instead of over each B-spline span. The notebooks therefore raise
the Bézier `quadrature_order` to 30, matching the published campaign settings.

The notebook uses the built-in Keplerian ephemeris so it works without the
external SPICE binary kernels (see [`kernels/README.md`](kernels/README.md)
for how to download them before any `--ephemeris spice` run):

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/simple_mars_trajectory_examples.ipynb
```

## Earlier stages: Levi-Civita in physical time and h-based Sundman

These two solvers precede the h-free method and remain available as
references. The physical-time Levi-Civita solver optimizes clamped B-splines
for the four Pythagorean primitives `(h, p, q, theta)`. With five control points and degree
two it has three spans and one free control point per primitive after endpoint
position and velocity elimination:

```bash
python -m optimizer.pythagorean_3d_bernstein \
  --ephemeris spice \
  --departure-date 2028-06-24 \
  --tof-days 460 \
  --spice-target-name "MARS BARYCENTER" \
  --n-rev 1 \
  --degree 2 \
  --n-ctrl 5 \
  --mode min-peak \
  --output output/pythagorean_3d_mars_deg2_nctrl5 \
  --show-plots \
  --quiet
```

Each run saves `solution.json`, `trajectory.csv`, the combined
`pythagorean_3d_solution.png`/`.pdf` trajectory-and-control figure, individual plots,
`pythagorean_3d_attempts.csv`, `comparison_summary.csv`, and
`pythagorean_3d_control_points.npz`. The NPZ stores both initial and optimized
primitive control points together with knots, configuration, convergence, and
reference-metric metadata. In `min-peak` mode the acceleration limit is the
optimized result and `--u-max` must be omitted; the squared peak variable and
the certificate coefficients are made dimensionless with the Bernstein peak
bound of the seed trajectory instead. In `energy` mode, `--u-max` is required
and acts as a fixed acceleration cap.

The min-peak certificate is a degree-80 Bernstein form (degree three, ten
control points) whose coefficients are active to about `1e-10` at the optimum,
so IPOPT reaches different nearby stationary points depending on where the
squared peak starts. `--peak-init-factor` (default `1.05`) sets that starting
value as a multiple of the seed bound; on the Mars case above the returned peak
moves between 0.2973 and 0.3066 mm/s^2 across factors from 1.001 to 20, and
some factors hit the iteration limit. Treat a single solve as an upper bound
and sweep the factor when the peak itself is the reported quantity.

### h-based Sundman solver

The same pipeline runs the h-based `(h, p, q, theta)` Sundman solver
(`optimizer/pythagorean_3d_sundman.py`) when asked for it. It uses the same
B-spline seed, the Sundman coordinate `s(t) = integral(dt/R)`, exact endpoint
elimination, and the B-spline peak to initialize the peak variable; the
solution goes to `<output>/pythagorean_sundman`:

```bash
python -m optimizer.optimizers --ephemeris spice --departure-date 2028-06-24 --tof-days 460 --spice-target-name "MARS BARYCENTER" --n-rev 1 --pythagorean-family hpq --quiet
```

Its hull degree is `9n` against `6n` for the h-free families at the same
spline degree `n`, and it carries one more primitive; the h-free solver is the
recommended default.

## Gondelach vs B-spline comparison campaign

The earlier study. Run the four kept comparison cases:

```bash
python experiments/compare_gondelach_fig2_fig3_bspline10.py --case mars --dep-step 20 --tof-step 20
python experiments/compare_gondelach_fig2_fig3_bspline10.py --case tempel1 --dep-step 20 --tof-step 20
python experiments/compare_gondelach_fig2_fig3_bspline10.py --case 1989ml --dep-step 20 --tof-step 20
python experiments/compare_gondelach_fig2_fig3_bspline10.py --case mercury --dep-step 20 --tof-step 20
```

Redraw the saved high-order Gondelach vs B-spline plots without rerunning the optimizers:

```bash
python experiments/postprocess_compare_gondelach_plots.py --case mars
```

The post-processed porkchops use calendar departure date on the x-axis and transfer time in years on the y-axis.

Run an additional B-spline variant in the same kept output folder, reusing the cached Gondelach grids and leaving the existing `bspline10` files untouched:

```bash
python experiments/run_bspline_variant_analysis.py --case mars --bspline-n-ctrl 12 --bspline-degree 5 --bspline-workers 4 --progress
```

Run a single-segment Bézier variant by specifying its control-point count.
The degree is inferred as `n_ctrl - 1`, so ten control points produce a
degree-nine Bézier curve. Output artifacts use a
`bezier_nctrl10_deg9_<run-id>` prefix:

```bash
python experiments/run_bspline_variant_analysis.py --case 1989ml --bezier-n-ctrl 10 --quadrature-order 30 --workers 4 --progress
```

Variant artifacts include a deterministic configuration run ID, for example
`bspline_nctrl12_deg5_a1b2c3d4_attempts.csv`. This prevents runs with different
solver settings from sharing a cache. Postprocessing accepts `12:5` when only
one matching run exists, or `12:5:a1b2c3d4` to select an explicit run.

Publication Pareto plots can combine multiple B-spline variants. By default, the postprocessor includes `10:3` and `10:5` when those cached files exist:

```bash
python experiments/postprocess_compare_gondelach_plots.py --case mars --figure-format pdf --no-plot-best-profiles
```

After generating a future 40-control-point case, include it explicitly:

```bash
python experiments/postprocess_compare_gondelach_plots.py --case mars --figure-format pdf --no-plot-best-profiles --pareto-bspline-variants 10:3 10:5 40:5
```

The kept output folders are:

```text
output/compare_gondelach_mars_bspline10_dep20d_tof20d/
output/compare_gondelach_tempel1_bspline10_dep20d_tof20d/
output/compare_gondelach_1989ml_bspline10_dep20d_tof20d/
output/compare_gondelach_mercury_bspline10_dep20d_tof20d/
```

Large Sundman continuation grids archive their per-run `trajectory.csv` files
after the grid completes. Each `dep_*/N*` group has a `trajectories_N*.zip` in
its departure directory; older `dep_*/tof_*/N*` grids use one
`trajectories.zip` per departure. The solution JSON, B-spline NPZ, selection files,
logs, and grid summaries remain in place so the grid can resume normally.
`experiments/plot_bspline_vs_sundman_profiles.py` reads either a loose CSV or
its archived copy. Use `--keep-trajectory-csv` on
`experiments/run_sundman_continuation_grid.py` to retain loose trajectories.
To compact an existing grid, run:

```bash
python -m experiments.compact_grid_trajectories output/<grid-name>
```

The compactor verifies each ZIP before removing its source CSVs and skips
groups with files modified in the past hour by default. Archived CSVs can be
restored with standard ZIP tools if another script needs their original paths.

## Layout

```text
BSPLINETRANSFER/
├── optimizer/
│   ├── optimizers.py                  two-stage pipeline (official entry point)
│   ├── sundman_hull_families.py       h-free Sundman families (official solver)
│   ├── pythagorean_3d_sundman.py      h-based Sundman solver (reference)
│   ├── pythagorean_3d_bernstein.py    Levi-Civita solver in physical time, SPICE setup
│   ├── pythagorean_3d_grid.py         same with node-wise thrust limiting
│   ├── planar_cubic_bernstein.py      Bernstein algebra and spline bases
│   ├── optimization_Bspline_freetf.py cylindrical B-spline minimum-Delta-V solver
│   ├── helpers_Bspline.py, orbit_utils.py, targets.py, canonical_units.py
│   ├── hodographic_ipopt.py, oneill_nelder_mead.py   Gondelach benchmark
├── experiments/
│   ├── compare_sundman_families.py, plot_two_spline_case.py, plot_transfer_3d.py,
│   │   plot_refinement_study.py, pareto_epsilon_constraint.py, run_sundman_continuation_grid.py
│   ├── compare_gondelach_fig2_fig3_bspline10.py and the reproduce_/postprocess_ scripts
│   ├── reference_metrics.py, spice_ephemeris.py
├── docs/            reproduction guides and saved results
├── kernels/         SPICE meta-kernels (binary kernels downloaded separately)
├── tests/
├── notebooks/
├── utils/
└── output/
```

## Dependencies

```bash
pip install -r requirements.txt
```

Core runtime dependencies are NumPy, SciPy, CasADi, and Matplotlib.

## Optimizer Scope

The `optimizer/` directory contains the official h-free Sundman solver and
pipeline, the two earlier Pythagorean stages kept as references (Levi-Civita
in physical time and the h-based Sundman solver), the cylindrical B-spline
minimum-Delta-V solver that seeds them, and the Gondelach hodographic
benchmark with its supporting units, orbit, target, and O'Neill Nelder-Mead
modules. Exploratory Radau, MEE and indirect optimizers are not part of the
repository.
