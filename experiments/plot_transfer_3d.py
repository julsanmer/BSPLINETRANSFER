"""3D view and out-of-plane profile of one SPICE Sundman solution.

Draws the transfer with the departure and target orbits over the transfer
window in the solver's rotated frame, plus the z and cylindrical-radius
histories against the target.  Reads ``solution.json`` (needs
``spice_boundary_data``) and ``trajectory.csv``.  Run from the repository root::

    python experiments/plot_transfer_3d.py <solution directory> <output.png>
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from experiments.spice_ephemeris import spice_state
from optimizer.pythagorean_3d_bernstein import CANONICAL_ACCEL_TO_MM_S2, DAYS_PER_CANONICAL_TIME

d = Path(sys.argv[1]); out = Path(sys.argv[2])
s = json.loads((d / "solution.json").read_text()); b = s["spice_boundary_data"]
R = np.array(b["rotation_matrix"]); mk = b["meta_kernel"]; target = b["target_name"]
data = np.genfromtxt(d / "trajectory.csv", delimiter=",", names=True)
x, y, z = data["x"], data["y"], data["z"]; days = data["time"] * DAYS_PER_CANONICAL_TIME
u = data["u_norm"] * CANONICAL_ACCEL_TO_MM_S2
t0, t1 = b["departure_mjd2000"], b["arrival_mjd2000"]
grid = t0 + days * (t1 - t0) / days[-1]
earth = np.array([R @ spice_state("EARTH", t, mk)[0] for t in grid])
tgt = np.array([R @ spice_state(target, t, mk)[0] for t in grid])
BLUE, ORANGE, AQUA, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
fig = plt.figure(figsize=(14, 6), facecolor="#fcfcfb")
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot(earth[:, 0], earth[:, 1], earth[:, 2], color=MUTED, lw=0.8, ls="--", label="Earth")
ax.plot(tgt[:, 0], tgt[:, 1], tgt[:, 2], color=ORANGE, lw=0.8, ls="--", label=target.title())
ax.plot(x, y, z, color=BLUE, lw=2, label="transfer")
ax.scatter([0], [0], [0], color="#eda100", s=60)
ax.scatter([x[0]], [y[0]], [z[0]], color="k", s=30); ax.scatter([x[-1]], [y[-1]], [z[-1]], color="k", marker="s", s=30)
ax.set(xlabel="x (AU)", ylabel="y (AU)", zlabel="z (AU)", title="Transfer and body orbits over the window")
lim = max(np.abs(np.r_[x, y, tgt[:, 0], tgt[:, 1]]).max(), 1.0)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim / 2, lim / 2)
ax.view_init(elev=22, azim=-60); ax.legend(fontsize=9, loc="upper left")
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(days, z, color=BLUE, lw=2, label="transfer z")
ax2.plot(days, tgt[:, 2], color=ORANGE, lw=0.9, ls="--", label=f"{target.title()} z")
ax2.axhline(0, color=MUTED, lw=0.8); ax2.set(ylabel="z (AU)", title="Out-of-plane motion"); ax2.legend(fontsize=9)
ax3 = fig.add_subplot(2, 2, 4)
ax3.plot(days, np.hypot(x, y), color=AQUA, lw=2, label="transfer ρ")
ax3.plot(days, np.hypot(tgt[:, 0], tgt[:, 1]), color=ORANGE, lw=0.9, ls="--", label=f"{target.title()} ρ")
ax3.set(xlabel="time (days)", ylabel="ρ (AU)", title="Cylindrical radius"); ax3.legend(fontsize=9)
for a in (ax2, ax3):
    a.grid(color="#e6e5e0", lw=0.6); a.set_facecolor("#fcfcfb"); a.spines[["top", "right"]].set_visible(False)
p = s["parameters"]
fig.suptitle(f"Earth–{target.title()} {s['family']} min-peak, degree {p['degree']}, {p['n_ctrl']} controls, "
             f"{p['tof_days']:.0f} d, N={p['n_rev']}: peak {s['required_peak_acceleration_mm_s2']:.4f} mm/s², "
             f"ΔV {s['delta_v_reference_km_s']:.3f} km/s, swept {s['swept_revolutions']:.3f} rev", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=130)
print(out, "| z range", z.min(), z.max(), "| rho range", np.hypot(x, y).min(), np.hypot(x, y).max(), "| min r", s["minimum_radius"])
