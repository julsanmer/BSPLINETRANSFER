"""Plot a degree / control-count / subdivision refinement study.

Reads ``comparison.csv`` written by ``experiments/compare_sundman_families.py``
(or, while a run is still going, the pipe-separated rows in ``stdout.log``)
and draws four panels against the number of controls, one line per degree,
with marker shape for the subdivision level: Delta-V, required peak
acceleration, IPOPT iterations and wall time.  Failed cells are drawn as
crosses on the iteration panel at the iteration cap.  Run from the repository
root::

    python experiments/plot_refinement_study.py <run directory> [--output file.png]
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIELDS = ("family", "degree", "n_ctrl", "spans", "subdivide", "hull_degree",
          "thrust_rows", "free_variables", "status", "checks_passed",
          "delta_v_km_s", "required_peak_mm_s2", "sampled_peak_mm_s2",
          "hull_bound_mm_s2", "hull_excess_percent", "ipopt_iterations",
          "wall_time_s", "swept_revolutions")
COLORS = {3: "#2a78d6", 5: "#eb6834", 7: "#1baf7a", 9: "#8b5cf6", 11: "#0b0b0b", 13: "#b45309"}
MARKERS = {0: "o", 1: "s", 2: "^", 3: "D"}
INK, MUTED = "#0b0b0b", "#52514e"


def load(directory):
    path = directory / "comparison.csv"
    if path.exists():
        return list(csv.DictReader(path.open()))
    rows = []
    for line in (directory / "stdout.log").read_text().splitlines():
        if " | " not in line:
            continue
        values = [v.strip() for v in line.split("|")]
        rows.append(dict(zip(FIELDS, values)))
    return rows


directory = Path(sys.argv[1])
target = (Path(sys.argv[sys.argv.index("--output") + 1])
          if "--output" in sys.argv else directory / "refinement_study.png")
rows = load(directory)
ok = [r for r in rows if r["checks_passed"] == "True"]
failed = [r for r in rows if r["checks_passed"] != "True"]
family = rows[0]["family"] if rows else "?"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "legend.frameon": False,
    "axes.titlesize": 11, "axes.titlelocation": "left"})
fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
panels = (("delta_v_km_s", "ΔV (km/s)", "Delta-V of the certified solution"),
          ("required_peak_mm_s2", "peak acceleration (mm/s²)", "Minimum certified peak"),
          ("ipopt_iterations", "IPOPT iterations", "Iterations (× = failed, at cap)"),
          ("wall_time_s", "wall time (s)", "Wall time"))
degrees = sorted({int(r["degree"]) for r in rows})
subs = sorted({int(r["subdivide"]) for r in rows})
for ax, (key, ylabel, title) in zip(axes.ravel(), panels):
    for degree in degrees:
        for sub in subs:
            pts = sorted((int(r["n_ctrl"]), float(r[key])) for r in ok
                         if int(r["degree"]) == degree and int(r["subdivide"]) == sub)
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=COLORS.get(degree, INK), marker=MARKERS.get(sub, "x"),
                        ms=6, lw=1.4 if sub == 0 else 0.9,
                        ls="-" if sub == 0 else ("--" if sub == 1 else ":"),
                        mfc="white" if sub else COLORS.get(degree, INK))
    if key == "ipopt_iterations":
        cap = max([float(r["ipopt_iterations"]) for r in ok] + [2500.0])
        for r in failed:
            ax.plot(int(r["n_ctrl"]), cap, "x", color=COLORS.get(int(r["degree"]), INK), ms=9, mew=2)
        ax.set_yscale("log")
    if key == "wall_time_s":
        ax.set_yscale("log")
    ax.set(xlabel="number of controls", ylabel=ylabel, title=title)
    ax.set_xticks(sorted({int(r["n_ctrl"]) for r in rows}))

handles = [plt.Line2D([], [], color=COLORS.get(d, INK), lw=2, label=f"degree {d}") for d in degrees]
handles += [plt.Line2D([], [], color=MUTED, marker=MARKERS.get(s, "x"), ls="-" if s == 0 else ("--" if s == 1 else ":"),
                       mfc="white" if s else MUTED, label=f"subdivide {s}") for s in subs]
axes[0, 0].legend(handles=handles, fontsize=9, ncol=2)
fig.suptitle(f"{family} refinement, Earth–Mars 2028-06-24, 460 d, 1 rev, min-peak hull: "
             f"{len(ok)} solved, {len(failed)} failed of {len(rows)} cells", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(target, dpi=130)
print(target, "| solved", len(ok), "| failed", len(failed), "| rows", len(rows))
