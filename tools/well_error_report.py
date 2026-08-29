#!/usr/bin/env python3
"""well_error_report.py — near-well vs far-field pressure-error reporting.

Compares a PINN pressure field (from `haql-rs run --grid N` → field.csv)
against the FDM reference field (from `benchmark_fdm_2p` → fdm_2p_results.csv)
and reports RMSE/MAE/max-error broken down by region:

  near-injector  : points within <radius> of the injector
  near-producer  : points within <radius> of the producer
  far-field      : points outside both radii
  global         : all points

Reporting/metrics only — it reads the same CSV artifacts the engine already
produces and never touches physics or training code.

Usage:
  well_error_report.py report --pinn field.csv --fdm fdm_2p_results.csv
                              [--radius 0.10] [--x-inj 0.05] [--y-inj 0.05]
                              [--x-prod 0.95] [--y-prod 0.95] [--json out.json]
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HAQL_ROOT = Path.home() / "Desktop" / "workspace" / "haql"
FDM_BIN = HAQL_ROOT / "build" / "src" / "benchmark_fdm_2p"
HAQL_RS = HAQL_ROOT / "build" / "src" / "haql-rs"

_FDM_RE = re = None


def load_csv(path: str) -> list:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] and rows[0][0].strip().lower() == "x":
        rows = rows[1:]  # header present (fdm_2p_results.csv)
    pts = []
    for r in rows:
        pts.append((float(r[0]), float(r[1]), float(r[2]), float(r[3])))
    return pts


def build_fdm_interpolator(fdm_pts: list):
    """Regular-mesh bilinear interpolator for the FDM field (corners on [0,1]²)."""
    xs = sorted({p[0] for p in fdm_pts})
    ys = sorted({p[1] for p in fdm_pts})
    nx, ny = len(xs), len(ys)
    grid = {}
    for x, y, p, _ in fdm_pts:
        grid[(x, y)] = p
    if nx < 2 or ny < 2:
        raise ValueError("FDM field too coarse for bilinear interpolation")

    def interp(x: float, y: float) -> float:
        x = min(1.0, max(0.0, x))
        y = min(1.0, max(0.0, y))
        # locate cell
        if x <= xs[0]:
            i = 0
        elif x >= xs[-1]:
            i = nx - 2
        else:
            i = 0
            while i + 1 < nx - 1 and xs[i + 1] < x:
                i += 1
        if y <= ys[0]:
            j = 0
        elif y >= ys[-1]:
            j = ny - 2
        else:
            j = 0
            while j + 1 < ny - 1 and ys[j + 1] < y:
                j += 1
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[j], ys[j + 1]
        tx = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
        ty = (y - y0) / (y1 - y0) if y1 > y0 else 0.0
        p00 = grid[(x0, y0)]
        p10 = grid[(x1, y0)]
        p01 = grid[(x0, y1)]
        p11 = grid[(x1, y1)]
        return (p00 * (1 - tx) * (1 - ty) + p10 * tx * (1 - ty)
                + p01 * (1 - tx) * ty + p11 * tx * ty)

    return interp


def region_stats(pinn_pts: list, interp, radius: float, wells: dict) -> dict:
    regions = {"near-injector": [], "near-producer": [], "far-field": [], "global": []}
    for x, y, p_pinn, sg_pinn in pinn_pts:
        p_fdm = interp(x, y)
        err = p_pinn - p_fdm
        d_inj = math.hypot(x - wells["inj"][0], y - wells["inj"][1])
        d_prod = math.hypot(x - wells["prod"][0], y - wells["prod"][1])
        regions["global"].append(err)
        if d_inj <= radius:
            regions["near-injector"].append(err)
        elif d_prod <= radius:
            regions["near-producer"].append(err)
        else:
            regions["far-field"].append(err)
    out = {}
    for name, errs in regions.items():
        n = len(errs)
        if n == 0:
            out[name] = {"n": 0, "rmse_psi": None, "mae_psi": None,
                         "max_abs_psi": None, "mean_bias_psi": None}
            continue
        rmse = math.sqrt(sum(e * e for e in errs) / n)
        mae = sum(abs(e) for e in errs) / n
        max_abs = max(abs(e) for e in errs)
        bias = sum(errs) / n
        out[name] = {"n": n, "rmse_psi": rmse, "mae_psi": mae,
                     "max_abs_psi": max_abs, "mean_bias_psi": bias}
    return out


def report(pinn_csv: str, fdm_csv: str, radius: float, wells: dict) -> dict:
    pinn_pts = load_csv(pinn_csv)
    fdm_pts = load_csv(fdm_csv)
    interp = build_fdm_interpolator(fdm_pts)
    stats = region_stats(pinn_pts, interp, radius, wells)
    # Well-block deltas: nearest PINN grid point vs FDM well block
    well_deltas = {}
    for name, (wx, wy) in wells.items():
        np_pt = min(pinn_pts, key=lambda p: (p[0] - wx) ** 2 + (p[1] - wy) ** 2)
        fdm_pt = min(fdm_pts, key=lambda p: (p[0] - wx) ** 2 + (p[1] - wy) ** 2)
        well_deltas[name] = {
            "pinn_psi": np_pt[2], "fdm_psi": fdm_pt[2],
            "delta_psi": np_pt[2] - fdm_pt[2],
            "pinn_sg": np_pt[3], "fdm_sg": fdm_pt[3],
        }
    return {"radius": radius, "wells": {k: list(v) for k, v in wells.items()},
            "regions": stats, "well_block_deltas": well_deltas}


def fmt_report(res: dict) -> str:
    lines = [f"Near-well error report (radius = {res['radius']:.2f} normalized units)"]
    lines.append(f"{'region':<16}{'n':>6}{'RMSE psi':>12}{'MAE psi':>12}{'max|err|':>12}{'bias':>12}")
    for name, s in res["regions"].items():
        if s["rmse_psi"] is None:
            lines.append(f"{name:<16}{s['n']:>6}{'—':>12}")
            continue
        lines.append(
            f"{name:<16}{s['n']:>6}{s['rmse_psi']:>12.2f}{s['mae_psi']:>12.2f}"
            f"{s['max_abs_psi']:>12.2f}{s['mean_bias_psi']:>12.2f}")
    lines.append("well-block deltas (PINN nearest grid point vs FDM well block):")
    for name, d in res["well_block_deltas"].items():
        lines.append(
            f"  {name:<14} PINN {d['pinn_psi']:8.1f} psi vs FDM {d['fdm_psi']:8.1f} psi "
            f"→ Δ {d['delta_psi']:+8.1f} psi   (Sg {d['pinn_sg']*100:.2f}% vs {d['fdm_sg']*100:.2f}%)")
    return "\n".join(lines)


def run_pipeline(workdir: str, epochs: int, interior: int, grid: int,
                 radius: float, quiet_fdm: bool = False) -> dict:
    """Drive FDM reference + PINN training + field dump, then report. Returns
    the report dict plus wall-clock and loss info."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if os.path.exists(Path.home() / ".haql" / "license.key"):
        env["HAQL_LICENSE"] = (Path.home() / ".haql" / "license.key").read_text().strip()

    t0 = time.time()
    fdm_cmd = [str(FDM_BIN), "--grid", "51", "--inj", "10000", "--prod", "20000",
               "--p-init", "4800", "--perm", "215", "--poro", "0.242",
               "--thick", "100", "--x-inj", "0.05", "--y-inj", "0.05",
               "--x-prod", "0.95", "--y-prod", "0.95"]
    if quiet_fdm:
        fdm_cmd.append("--quiet")
    fdm = subprocess.run(fdm_cmd, capture_output=True, text=True, timeout=300,
                         cwd=str(workdir), env=env)
    if fdm.returncode != 0:
        raise RuntimeError(f"FDM failed: {fdm.stderr}")
    fdm_time_s = time.time() - t0
    # Non-quiet mode prints "Producer: p=3840 psi, Sg=0.086" etc.
    re = __import__("re")
    m = re.search(r"Producer: p=([\d.]+) psi, Sg=([\d.eE+-]+)", fdm.stdout)
    if m:
        t_prod, t_sg = float(m.group(1)), float(m.group(2))
        mi = re.search(r"Injector: p=([\d.]+) psi", fdm.stdout)
        t_inj = float(mi.group(1)) if mi else 4801.0
    else:
        # Quiet-mode one-liner (kept for --quiet_fdm)
        m = re.search(r"FDM inj=([\d.]+) prod=([\d.]+) sg=([\d.eE+-]+)", fdm.stdout)
        if not m:
            raise RuntimeError(f"FDM output not understood: {fdm.stdout[:300]}")
        t_inj, t_prod, t_sg = float(m.group(1)), float(m.group(2)), float(m.group(3))

    t1 = time.time()
    pinn_cmd = [str(HAQL_RS), "run",
                "--epochs", str(epochs), "--interior", str(interior),
                "--boundary", "100", "--initial", "50", "--lr", "0.001",
                "--t-max", "150", "--eval-time", "100",
                "--lambda-oil", "1.0", "--lambda-gas", "1.0",
                "--lambda-bc", "2.0", "--lambda-ic", "5.0",
                "--lambda-well", "0.5", "--weight-well", "50.0",
                "--well-pde", "50",
                "--target-inj", f"{t_inj:.4f}", "--target-prod", f"{t_prod:.4f}",
                "--target-sg", f"{t_sg:.6f}",
                "--quiet", "--grid", str(grid)]
    pinn = subprocess.run(pinn_cmd, capture_output=True, text=True, timeout=36000,
                          cwd=str(workdir), env=env)
    if pinn.returncode != 0:
        raise RuntimeError(f"haql-rs failed: {pinn.stderr}")
    pinn_time_s = time.time() - t1
    field = workdir / "field.csv"
    if not field.exists():
        raise RuntimeError("field.csv not written by haql-rs run --grid")

    # Parse well table from run stdout (same regexes as engine.py)
    import re
    clean = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", pinn.stdout)
    p_inj = re.search(r"Injector\s+pressure\s*[│|]\s*(-?\d+)", clean)
    p_prod = re.search(r"Producer\s+pressure\s*[│|]\s*(-?\d+)", clean)
    sg = re.search(r"Producer\s+Sg\s*[│|]\s*(-?[\d.]+)%", clean)
    loss = re.search(r"Total\s+([\d.eE+-]+)", clean)
    total_loss = re.search(r"Total loss:?\s+([\d.eE+-]+)", clean)
    loss_val = None
    if loss:
        loss_val = float(loss.group(1))
    elif total_loss:
        loss_val = float(total_loss.group(1))

    res = report(str(field), str(workdir / "fdm_2p_results.csv"), radius,
                 {"inj": (0.05, 0.05), "prod": (0.95, 0.95)})
    res["wall_clock_s"] = {"fdm": fdm_time_s, "pinn_train": pinn_time_s,
                           "total": time.time() - t0}
    res["run"] = {"epochs": epochs, "interior": interior, "grid": grid,
                  "target_inj_psi": t_inj, "target_prod_psi": t_prod,
                  "target_sg": t_sg,
                  "pinn_inj_psi": float(p_inj.group(1)) if p_inj else None,
                  "pinn_prod_psi": float(p_prod.group(1)) if p_prod else None,
                  "pinn_sg_pct": float(sg.group(1)) if sg else None,
                  "total_loss": loss_val}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="compute metrics from existing CSVs")
    rp.add_argument("--pinn", required=True)
    rp.add_argument("--fdm", required=True)
    rp.add_argument("--radius", type=float, default=0.10)
    rp.add_argument("--json", default="")
    runp = sub.add_parser("run", help="run FDM + PINN field dump, then report")
    runp.add_argument("--workdir", default=str(Path.cwd() / "nearwell-report"))
    runp.add_argument("--epochs", type=int, default=20)
    runp.add_argument("--interior", type=int, default=500)
    runp.add_argument("--grid", type=int, default=101)
    runp.add_argument("--radius", type=float, default=0.10)
    runp.add_argument("--json", default="")
    args = ap.parse_args()

    if args.cmd == "report":
        res = report(args.pinn, args.fdm, args.radius,
                     {"inj": (0.05, 0.05), "prod": (0.95, 0.95)})
    else:
        res = run_pipeline(args.workdir, args.epochs, args.interior,
                           args.grid, args.radius)
    print(fmt_report(res))
    if getattr(args, "json", ""):
        Path(args.json).write_text(json.dumps(res, indent=1))
        print(f"\nJSON → {args.json}")


if __name__ == "__main__":
    main()