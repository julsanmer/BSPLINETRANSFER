"""Coarse Earth-Dionysus B-spline-only scan (stage one of the two-stage pipeline).

Solves only the cylindrical B-spline stage on a departure x TOF x revolution
grid to locate well-phased cells before any Sundman solve.  Run from the
repository root; results go to ``tmp/dionysus_scan/scan.csv``::

    python experiments/scan_bspline_cells_dionysus.py
"""
import csv, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp/dionysus_scan"
DEPS = [(datetime(2030, 1, 1) + timedelta(days=183 * k)).strftime("%Y-%m-%d") for k in range(7)]
TOFS = [1500, 2000, 2500, 3000, 3500]
REVS = [2, 3, 4]

def cell(dep, tof, n):
    d = OUT / f"dep_{dep}" / f"N{n}" / f"tof_{tof}"
    cmd = [sys.executable, "-m", "optimizer.optimizers", "--ephemeris", "spice",
           "--departure-date", dep, "--tof-days", str(tof), "--n-rev", str(n),
           "--spice-meta-kernel", "kernels/fasttransfer_dionysus.tm",
           "--spice-target-name", "DIONYSUS", "--prepare-only", "--quiet",
           "--output", str(d)]
    row = {"departure": dep, "tof_days": tof, "n_rev": n, "status": "", "bspline_dv_km_s": "", "bspline_peak_mm_s2": ""}
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        seed = d / "pythagorean_sundman_seed.json"
        if seed.exists():
            s = json.loads(seed.read_text())["source_bspline"]
            row.update(status="ok", bspline_dv_km_s=f"{s['delta_v_reference_km_s']:.4f}",
                       bspline_peak_mm_s2=f"{1000 * s['peak_acceleration_m_s2']:.4f}")
        else:
            row["status"] = (p.stderr.strip().splitlines() or ["no seed"])[-1][:80]
    except subprocess.TimeoutExpired:
        row["status"] = "timeout"
    return row

rows = []
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(cell, dep, tof, n) for dep in DEPS for n in REVS for tof in TOFS]
    for f in as_completed(futures):
        r = f.result(); rows.append(r)
        print(" | ".join(str(r[k]) for k in r), flush=True)
rows.sort(key=lambda r: (r["departure"], r["n_rev"], r["tof_days"]))
with (OUT / "scan.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", OUT / "scan.csv")
