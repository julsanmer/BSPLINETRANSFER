# Earth–Dionysus with the h-free Sundman map

First asteroid case for the h-free (two-spline) Sundman families, chosen because
3671 Dionysus is eccentric (e = 0.544), inclined (i = 13.5 deg) and reaches
3.4 AU, so the out-of-plane motion and the `rho > 0` floor matter in a way they
do not for Mars. Companion to `docs/hfree_earth_mars.md`; same solver, same
shared-seed comparison script, same six-panel plot.

All commands run from the repository root with `.venv_plot/bin/python`.

## Ephemeris

`kernels/fasttransfer_dionysus.tm` loads the JPL Horizons SPK
`kernels/dionysus_2028_2045.bsp` (object ID 20003671, 2028-01-01 to 2045-01-01)
and maps the name `DIONYSUS` to that ID. The download recipe is in
`kernels/README.md`. Osculating elements on 2030-01-01: a = 2.197 AU,
e = 0.544, i = 13.53 deg, period 1189 d; perihelion passages on 2030-02-13,
2033-05-18, 2036-08-18.

## Choosing a cell

Phasing dominates for Dionysus, so a coarse B-spline-only scan (stage one of
the two-stage pipeline, no Sundman solve) was run first:

```bash
.venv_plot/bin/python experiments/scan_bspline_cells_dionysus.py
```

Grid: departures 2030-01-01 to 2033-01-03 every 183 d (7), TOF 1500 to 3500 d
every 500 d (5), N = 2, 3, 4; all 105 cells solved. Results in
`docs/results/hfree_dionysus/bspline_scan_2030_2033.csv`. Best cells by
B-spline Delta-V (uncertified, minimum-Delta-V objective, no cap):

| Departure | TOF (d) | N | B-spline dV (km/s) | B-spline peak (mm/s²) |
| --- | --- | --- | --- | --- |
| 2030-07-03 | 1500 | 2 | 14.31 | 0.760 |
| 2031-01-02 | 1500 | 2 | 14.43 | 0.263 |
| 2032-07-04 | 2000 | 3 | 14.99 | 0.511 |
| 2033-01-03 | 2000 | 3 | 15.05 | 0.227 |

The 2031-01-02 / 1500 d / N = 2 cell was taken for the Sundman solves because
it combines a low Delta-V with the lowest seed peak.

## Minimum-peak solve

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py \
  --departure-date 2031-01-02 --tof-days 1500 --n-rev 2 \
  --spice-meta-kernel kernels/fasttransfer_dionysus.tm --spice-target-name DIONYSUS \
  --mode min-peak --thrust-enforcement hull \
  --configs two-spline-quadrant:5:14:0 two-spline:5:14:0 hpq:5:14 two-spline-quadrant:7:18:0 \
  --output output/sundman_families_dionysus_2031-01-02_tof1500d_rev2_minpeak_hull
```

Shared B-spline seed: dV 14.4257 km/s, peak 0.2634 mm/s². Results
(`docs/results/hfree_dionysus/minpeak_2031-01-02_tof1500_rev2.csv`):

| Family | Degree | Controls | Hull degree | Thrust rows | Status | Certified peak (mm/s²) | dV (km/s) | Iterations | Wall (s) | Swept rev |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| two-spline-quadrant | 5 | 14 | 30 | 279 | Solve_Succeeded, checks pass | 0.131221 | 16.5518 | 72 | 1.9 | 2.025 |
| two-spline | 5 | 14 | 30 | 279 | Solve_Succeeded, checks pass | 0.131221 | 16.5518 | 79 | 2.1 | 2.025 |
| hpq (reference) | 5 | 14 | 45 | 414 | Solve_Succeeded, checks pass | 0.128009 | 16.4120 | 105 | 6.9 | – |
| two-spline-quadrant | 7 | 18 | 42 | 473 | Solve_Succeeded, checks pass | 0.127244 | 16.3817 | 275 | 19.6 | 2.025 |

The quadrant and base maps return the same solution to six decimals, as on
Mars. The `hpq` reference finds a slightly lower peak at the same nominal size
because it carries 40 free variables against 30; the quadrant map matches it at
degree 7 with 18 controls. Hull excess is zero in every row (the bound is
attained at the optimum).

Six-panel figure of the degree-5 quadrant solution:

```bash
.venv_plot/bin/python experiments/plot_two_spline_case.py \
  output/sundman_families_dionysus_2031-01-02_tof1500d_rev2_minpeak_hull/two-spline-quadrant_deg5_ctrl14_sub0 \
  --output docs/results/hfree_dionysus/quadrant_deg5_ctrl14_minpeak.png
```

3D view with both body orbits and the z and rho histories against Dionysus:

```bash
.venv_plot/bin/python experiments/plot_transfer_3d.py \
  output/sundman_families_dionysus_2031-01-02_tof1500d_rev2_minpeak_hull/two-spline-quadrant_deg5_ctrl14_sub0 \
  docs/results/hfree_dionysus/quadrant_deg5_ctrl14_minpeak_3d.png
```

What the figures show: the transfer spirals from 1.0 to 3.37 AU over 2.025
revolutions with the thrust magnitude on the certified bound for 54 % of the
flight; z stays within 0.1 AU of the ecliptic for the first 1200 days and then
climbs to the arrival value of 0.38 AU, so the plane change is made near
aphelion; both primitives stay in the open quadrant (p, q in 0.70 to 1.24), so
the `rho_min` floor is never active; minimum radius 0.983 AU.

## Capped minimum-Delta-V solve

```bash
.venv_plot/bin/python experiments/compare_sundman_families.py \
  --departure-date 2031-01-02 --tof-days 1500 --n-rev 2 \
  --spice-meta-kernel kernels/fasttransfer_dionysus.tm --spice-target-name DIONYSUS \
  --mode min-dv --u-max-mm-s2 0.30 --thrust-enforcement hull \
  --configs two-spline-quadrant:5:14:0 two-spline:5:14:0 hpq:5:14 \
  --output output/sundman_families_dionysus_2031-01-02_tof1500d_rev2_mindv_cap0p30_hull
```

Results (`docs/results/hfree_dionysus/mindv_cap0p30_2031-01-02_tof1500_rev2.csv`):

| Family | Degree | Controls | Status | dV (km/s) | Sampled peak (mm/s²) | Hull bound (mm/s²) | Hull excess (%) | Iterations | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| two-spline-quadrant | 5 | 14 | Solve_Succeeded, checks pass | 12.2521 | 0.296490 | 0.300000 | 1.184 | 55 | 5.8 |
| two-spline | 5 | 14 | Solve_Succeeded, checks pass | 12.2521 | 0.296490 | 0.300000 | 1.184 | 47 | 5.2 |
| hpq (reference) | 5 | 14 | Solve_Succeeded, checks pass | 11.8726 | 0.298581 | 0.300000 | 0.475 | 2095 | 335.6 |

The cap of 0.30 mm/s² sits just above the seed peak. The two h-free maps agree
to six decimals; `hpq` reaches 0.38 km/s lower with its extra fibre variables
but needs 2095 iterations and 336 s against 55 iterations and 6 s.

## Limits

- One cell only; no continuation over TOF or departure yet. The scan table
  suggests the 2033-01-03 / 2000 d / N = 3 cell as the next one.
- Minimum-peak Delta-V (16.5 km/s) is high by construction, since the
  objective spreads thrust over the whole flight; the capped run (12.25 km/s)
  is the representative Delta-V for this cell.
- The B-spline scan values are uncertified minimum-Delta-V results used only
  for phasing; they are not comparable to the certified rows above.
