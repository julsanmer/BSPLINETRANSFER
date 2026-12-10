# BSPLINETRANSFER Architecture

## Current Scope

The official workflow is the two-stage pipeline `optimizer/optimizers.py`:
a minimum-Delta-V cylindrical B-spline seed followed by h-free Sundman
shaping (`optimizer/sundman_hull_families.py`, default family
`two-spline-quadrant`, `rho = 2 p q`) with the rational-Bezier hull thrust
certificate. The two earlier Pythagorean stages, Levi-Civita in physical time
(`pythagorean_3d_bernstein.py`) and the h-based Sundman solver
(`pythagorean_3d_sundman.py`), are kept as references and provide the SPICE
boundary setup, the Sundman time map and the hull function that the h-free
module reuses. The Gondelach vs cylindrical B-spline study for Mars, Tempel 1,
1989 ML, and Mercury (below) is the earlier paper workflow and still runs.

## Dependency Map: official pipeline

```mermaid
flowchart TD
    pipeline["optimizer/optimizers.py"]
    hfree["optimizer/sundman_hull_families.py (official)"]
    hpq["optimizer/pythagorean_3d_sundman.py (h-based reference)"]
    lc["optimizer/pythagorean_3d_bernstein.py (Levi-Civita, SPICE setup)"]
    bern["optimizer/planar_cubic_bernstein.py (Bernstein algebra)"]
    bspline["optimizer/optimization_Bspline_freetf.py (seed)"]
    metrics["experiments/reference_metrics.py"]
    spice["experiments/spice_ephemeris.py"]
    compare["experiments/compare_sundman_families.py"]

    pipeline --> bspline
    pipeline --> hfree
    pipeline --> hpq
    compare --> pipeline
    compare --> hfree
    compare --> hpq
    hfree --> hpq
    hfree --> lc
    hfree --> bern
    hfree --> metrics
    hpq --> lc
    hpq --> bern
    lc --> bern
    lc --> spice
```

## Dependency Map: Gondelach vs B-spline study

```mermaid
flowchart TD
    compare["experiments/compare_gondelach_fig2_fig3_bspline10.py"]
    fig2["experiments/reproduce_gondelach_fig2.py"]
    fig3["experiments/reproduce_gondelach_fig3.py"]
    cyl["experiments/reproduce_gondelach_fig2_bspline_cylindrical.py"]
    bspline["optimizer/optimization_Bspline_freetf.py"]
    helpers["optimizer/helpers_Bspline.py"]
    oneill["optimizer/oneill_nelder_mead.py"]
    units["optimizer/canonical_units.py"]
    orbit["optimizer/orbit_utils.py"]
    utils["utils/utils.py"]
    targets["optimizer/targets.py"]

    compare --> fig2
    compare --> fig3
    compare --> cyl
    fig3 --> oneill
    cyl --> bspline
    cyl --> units
    cyl --> utils
    bspline --> helpers
    bspline --> orbit
    bspline --> targets
    helpers --> utils
```

## Entry point of the Gondelach vs B-spline study

Use `experiments/compare_gondelach_fig2_fig3_bspline10.py` with one of these cases:

- `mars`
- `tempel1`
- `1989ml`
- `mercury`

Always pass the active grid settings:

```bash
--dep-step 20 --tof-step 20
```

Use `experiments/postprocess_compare_gondelach_plots.py` to redraw plots from
saved grids, Gondelach coefficients, and B-spline control points. Postprocessing
never launches an optimizer.

The active grids are defined only by inclusive minimum/maximum values and
`--dep-step`/`--tof-step`; count-based grid options are not supported.

## Kept Outputs

Only these generated comparison folders are retained:

- `output/compare_gondelach_mars_bspline10_dep20d_tof20d/`
- `output/compare_gondelach_tempel1_bspline10_dep20d_tof20d/`
- `output/compare_gondelach_1989ml_bspline10_dep20d_tof20d/`
- `output/compare_gondelach_mercury_bspline10_dep20d_tof20d/`

## Optimizer Scope

The tracked optimizer modules are:

- `canonical_units.py`
- `helpers_Bspline.py`
- `oneill_nelder_mead.py`
- `optimization_Bspline_freetf.py`
- `orbit_utils.py`
- `targets.py`

Exploratory Radau, indirect, and standalone Gondelach optimizer prototypes are
kept locally but ignored by Git because they are not used by the paper
experiments.
