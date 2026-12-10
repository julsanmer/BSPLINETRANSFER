"""Six-panel summary of one h-free Sundman solution.

Reads ``solution.json`` and ``trajectory.csv`` written by
``optimizer.sundman_hull_families`` with ``--family two-spline``
(``rho = p^2 - q^2``) or ``--family two-spline-quadrant`` (``rho = 2 p q``)
and saves ``hfree_case.png`` (or ``--output``).  Run from the repository root::

    python experiments/plot_two_spline_case.py <solution directory>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimizer.pythagorean_3d_bernstein import (
    CANONICAL_ACCEL_TO_MM_S2, DAYS_PER_CANONICAL_TIME)

BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"

directory = Path(sys.argv[1])
target = (Path(sys.argv[sys.argv.index("--output") + 1])
          if "--output" in sys.argv else directory / "hfree_case.png")
summary = json.loads((directory / "solution.json").read_text())
MAPS = {"two-spline": "h-free (ρ = p² − q²)",
        "two-spline-quadrant": "h-free quadrant (ρ = 2pq)"}
family = summary.get("family")
raw_target = str(summary["parameters"].get("spice_target_name") or "target")
target_label = raw_target.replace(" BARYCENTER", "").title()
if family not in MAPS:
    raise SystemExit("this script plots two-spline and two-spline-quadrant solutions")
data = np.genfromtxt(directory / "trajectory.csv", delimiter=",", names=True)
days = data["time"] * DAYS_PER_CANONICAL_TIME
sigma, x, y, z, radius = (data[k] for k in ("sigma", "x", "y", "z", "R"))
u = {k: data[f"u_{k}"] * CANONICAL_ACCEL_TO_MM_S2
     for k in ("rho", "theta", "z", "norm")}
bound = summary["continuous_bernstein_bound_for_returned_trajectory_mm_s2"]
rho = np.hypot(x, y)
if family == "two-spline-quadrant":
    p = np.sqrt(0.5 * (radius + z))
    q = np.sqrt(0.5 * (radius - z))
    q_scale, q_label = 1.0, "q"
else:
    p = np.sqrt(0.5 * (radius + rho))
    q = z / (2.0 * p)
    q_scale, q_label = 20.0, "20 × q"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "legend.frameon": False,
    "axes.titlesize": 11, "axes.titlelocation": "left"})
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

ax = axes[0, 0]
angle = np.linspace(0.0, 2.0 * np.pi, 400)
for r_orbit, label in ((radius[0], "departure radius"), (radius[-1], "arrival radius")):
    ax.plot(r_orbit * np.cos(angle), r_orbit * np.sin(angle), color=MUTED,
            lw=0.8, ls=(0, (4, 3)))
ax.plot(x, y, color=BLUE, lw=2, label="transfer")
theta = np.arctan2(y, x)
picks = np.linspace(0, len(x) - 1, 28).astype(int)
ux = u["rho"] * np.cos(theta) - u["theta"] * np.sin(theta)
uy = u["rho"] * np.sin(theta) + u["theta"] * np.cos(theta)
ax.quiver(x[picks], y[picks], ux[picks], uy[picks], color=ORANGE, width=0.004,
          scale=bound * 14, label="thrust direction")
ax.plot(0, 0, "o", color="#eda100", ms=9)
ax.plot(x[0], y[0], "o", color=INK, ms=7)
ax.plot(x[-1], y[-1], "s", color=INK, ms=7)
ax.annotate("Earth", (x[0], y[0]), textcoords="offset points", xytext=(-44, -4))
ax.annotate(target_label, (x[-1], y[-1]), textcoords="offset points", xytext=(8, 8))
ax.set_aspect("equal")
ax.set(xlabel="x (AU)", ylabel="y (AU)", title="Trajectory in the ecliptic plane")
ax.legend(loc="lower left", fontsize=9)

ax = axes[0, 1]
ax.axhline(bound, color=INK, lw=1, ls=(0, (4, 3)), label="certified hull bound")
ax.plot(days, u["norm"], color=BLUE, lw=2, label="magnitude")
ax.set(xlabel="time (days)", ylabel="thrust acceleration (mm/s²)",
       title="Thrust magnitude", ylim=(0, bound * 1.15))
ax.legend(loc="lower center", fontsize=9)

ax = axes[0, 2]
for key, color, label in (("rho", BLUE, "radial"), ("theta", ORANGE, "transverse"),
                          ("z", AQUA, "out of plane")):
    ax.plot(days, u[key], color=color, lw=2, label=label)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set(xlabel="time (days)", ylabel="thrust acceleration (mm/s²)",
       title="Thrust components (cylindrical)")
ax.legend(fontsize=9)

ax = axes[1, 0]
ax.plot(u["rho"], u["theta"], color=BLUE, lw=2, label="thrust curve")
ax.plot(bound * np.cos(angle), bound * np.sin(angle), color=INK, lw=1,
        ls=(0, (4, 3)), label="certified hull bound")
ax.plot(u["rho"][0], u["theta"][0], "o", color=INK, ms=7)
ax.plot(u["rho"][-1], u["theta"][-1], "s", color=INK, ms=7)
ax.annotate("departure", (u["rho"][0], u["theta"][0]),
            textcoords="offset points", xytext=(8, 6))
ax.annotate("arrival", (u["rho"][-1], u["theta"][-1]),
            textcoords="offset points", xytext=(8, -12))
ax.set_aspect("equal")
ax.set(xlabel="radial (mm/s²)", ylabel="transverse (mm/s²)",
       title="Thrust curve inside the bound (in-plane view)")
ax.legend(loc="center", fontsize=9)

ax = axes[1, 1]
ax.plot(sigma, p, color=BLUE, lw=2, label="p")
ax.plot(sigma, q_scale * q, color=ORANGE, lw=2, label=q_label)
ax.plot(sigma, radius, color=AQUA, lw=2, label="r = p² + q²")
ax.set(xlabel="spline parameter σ", ylabel="primitive value (√AU, AU for r)",
       title="Primitives p, q and the radius")
ax.legend(fontsize=9)

ax = axes[1, 2]
ax.plot(sigma, days, color=BLUE, lw=2, label="Sundman time map")
ax.plot([0, 1], [0, days[-1]], color=MUTED, lw=1, ls=(0, (4, 3)),
        label="uniform in time")
ax.set(xlabel="spline parameter σ", ylabel="time (days)",
       title="Time against the Sundman variable (dt = r ds)")
ax.legend(fontsize=9)

parameters = summary["parameters"]
fig.suptitle(
    f"{MAPS[family]} Sundman solution, degree {parameters['degree']}, "
    f"{parameters['n_ctrl']} controls, {parameters['mode']}: "
    f"peak {summary['required_peak_acceleration_mm_s2']:.4f} mm/s², "
    f"ΔV {summary['delta_v_reference_km_s']:.3f} km/s",
    x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.96))
target.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(target, dpi=130)
print(target, "| z range (AU):", z.min(), z.max(), "| q range:", q.min(), q.max(),
      "| peak day:", days[np.argmax(u["norm"])],
      "| fraction of time above 99% of peak:", np.mean(u["norm"] > 0.99 * u["norm"].max()))
