#!/usr/bin/env python3
"""Haql — engineer-readable reservoir plots (maps + wells + time + QC).

Inputs (from haql-rs / benchmark_fdm_2p):
  grid csv  (--dump): x,y,p_psi,Sg   (x,y non-dim [0,1])
  ts csv    (--ts):   t_days,p_inj_psi,p_prod_psi,sg_prod
  pinn csv  (--pinn): same schema as grid csv (optional overlay)

Outputs (fixed legends, ft units, wells marked):
  01_map_p.png  02_map_sg.png  03_wells_time.png
  04_rates.png   05_pvt_relperm.png  06_mass.png

Usage:
  python3 tools/plot_results.py <grid.csv> [--ts ts.csv] [--pinn pinn.csv]
      [--L 10000] [--pi 4800] [--inj 10000] [--prod 20000] [--tmax 100]
      [--x-inj 0.05] [--y-inj 0.05] [--x-prod 0.95] [--y-prod 0.95] [--save]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# SPE-1 PVT (Odeh 1981) — mirrors spe1_pvt_data() in include/haql/pinn/twophase.h
SPE1_PVT = np.array([
    [4014.7, 1.3839, 0.001530, 564.0, 0.7581, 0.0155],
    [4500.0, 1.3591, 0.001348, 564.0, 0.7287, 0.0160],
    [5000.0, 1.3341, 0.001200, 564.0, 0.6993, 0.0165],
    [5500.0, 1.3090, 0.001080, 564.0, 0.6699, 0.0170],
    [6000.0, 1.2840, 0.000982, 564.0, 0.6404, 0.0175],
    [6500.0, 1.2590, 0.000900, 564.0, 0.6110, 0.0180],
    [7000.0, 1.2340, 0.000830, 564.0, 0.5816, 0.0185],
    [7500.0, 1.2090, 0.000771, 564.0, 0.5521, 0.0190],
    [8000.0, 1.1840, 0.000720, 564.0, 0.5227, 0.0195],
    [8500.0, 1.1590, 0.000675, 564.0, 0.4932, 0.0200],
    [9000.0, 1.1340, 0.000636, 564.0, 0.4638, 0.0205],
])
SGC, SOR = 0.05, 0.20
SG_MAX = 1.0 - SOR - SGC  # mobile window reference


def load_grid(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    # genfromtxt lowercases names: Sg -> sg, p_psi stays p_psi
    names = {n.lower(): n for n in data.dtype.names}
    xs = data[names["x"]]
    ys = data[names["y"]]
    nx = len(np.unique(np.round(xs, 9)))
    ny = len(np.unique(np.round(ys, 9)))
    pkey = names.get("p_psi", names.get("p", list(names.values())[2]))
    p = data[pkey].reshape(nx, ny).T
    sg = None
    if "sg" in names:
        sg = data[names["sg"]].reshape(nx, ny).T
    return xs[:nx], ys[:ny], p, sg


def load_ts(path):
    t, pi, pp, sg = [], [], [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("t_"):
                continue
            a = line.split(",")
            t.append(float(a[0])); pi.append(float(a[1]))
            pp.append(float(a[2])); sg.append(float(a[3]))
    return np.array(t), np.array(pi), np.array(pp), np.array(sg)


def well_markers(ax, x_inj, y_inj, x_prod, y_prod, L):
    ax.plot([x_inj * L], [y_inj * L], marker="^", color="cyan",
            markersize=11, markeredgecolor="black", label="INJ", zorder=5)
    ax.plot([x_prod * L], [y_prod * L], marker="o", color="red",
            markersize=11, markeredgecolor="black", label="PROD", zorder=5)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)


def plot_map_p(x_nd, y_nd, p, L, p_i, inj, prod, x_inj, y_inj, x_prod, y_prod, tmax, fname):
    X, Y = x_nd * L, y_nd * L
    vmin = min(p.min(), p_i * 0.7)
    vmax = p_i + 200.0
    fig, ax = plt.subplots(figsize=(7.5, 6))
    c = ax.contourf(X, Y, p, levels=50, cmap="bwr", vmin=vmin, vmax=vmax)
    ax.contour(X, Y, p, levels=10, colors="k", linewidths=0.4, alpha=0.35)
    well_markers(ax, x_inj, y_inj, x_prod, y_prod, L)
    ax.set_xlabel("x (ft)")
    ax.set_ylabel("y (ft)")
    ax.set_aspect("equal")
    ax.set_title(f"Pressure (psia)  t={tmax:g}d  "
                 f"pmin={p.min():.0f} pmax={p.max():.0f} pavg={p.mean():.0f}  "
                 f"pi={p_i:.0f}\nINJ {inj:g} Mscf/d  PROD {prod:g} STB/d")
    fig.colorbar(c, ax=ax, label="p (psia)")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_map_sg(x_nd, y_nd, sg, L, inj, prod, x_inj, y_inj, x_prod, y_prod, tmax, fname):
    X, Y = x_nd * L, y_nd * L
    fig, ax = plt.subplots(figsize=(7.5, 6))
    c = ax.contourf(X, Y, sg, levels=np.linspace(0, 0.8, 41), cmap="hot", vmin=0, vmax=0.8)
    ax.contour(X, Y, sg, levels=8, colors="k", linewidths=0.4, alpha=0.35)
    well_markers(ax, x_inj, y_inj, x_prod, y_prod, L)
    ax.set_xlabel("x (ft)")
    ax.set_ylabel("y (ft)")
    ax.set_aspect("equal")
    ax.set_title(f"Gas saturation Sg  t={tmax:g}d  "
                 f"sgmin={sg.min():.3f} sgmax={sg.max():.3f} sgavg={sg.mean():.3f}\n"
                 f"cap 0.8 (Sor={SOR}, Sgc={SGC})")
    fig.colorbar(c, ax=ax, label="Sg")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_wells_time(ts, pinn_ts, p_i, fname):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    if ts is not None:
        t, pi, pp, sg = ts
        ax1.plot(t, pi, "c^-", ms=4, label="inj FDM")
        ax1.plot(t, pp, "ro-", ms=4, label="prod FDM")
    if pinn_ts is not None:
        t2, pi2, pp2, sg2 = pinn_ts
        ax1.plot(t2, pi2, "c--", label="inj PINN")
        ax1.plot(t2, pp2, "r--", label="prod PINN")
    ax1.axhline(p_i, color="k", ls=":", label=f"pi={p_i:.0f}")
    ax1.set_ylabel("p (psia)")
    ax1.set_title("Well pressures vs time (dashed=PINN, solid=FDM)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    if ts is not None:
        ax2.plot(t, sg, "r-", label="Sg_prod FDM")
    if pinn_ts is not None:
        ax2.plot(t2, sg2, "r--", label="Sg_prod PINN")
    ax2.axhline(SGC, color="k", ls=":", label="Sgc")
    ax2.axhline(0.8, color="k", ls="--", label="cap 0.8")
    ax2.set_ylabel("Sg_prod")
    ax2.set_xlabel("t (days)")
    ax2.set_title("Producer gas saturation vs time")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_rates(ts, inj_rate, prod_rate, fname):
    # Rates are controls (constant); GOR proxy from Sg via Corey.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    if ts is not None:
        t, pi, pp, sg = ts
        kro = np.clip((1 - sg - SOR) / (1 - SOR - SGC), 0, 1) ** 3
        krg = np.clip((sg - SGC) / (1 - SOR - SGC), 0, 1) ** 3
        gor = np.where(kro > 1e-6, 564.0 + 1000.0 * krg / np.maximum(kro, 1e-6), 564.0)
        ax1.plot(t, np.full_like(t, prod_rate), "g-", label="oil target STB/d")
        ax1.plot(t, np.full_like(t, inj_rate), "b-", label="gas inj Mscf/d")
        ax2.plot(t, gor, "m-", label="GOR proxy scf/stb")
    ax1.set_ylabel("rate")
    ax1.set_title(f"Well controls  PROD {prod_rate:g} STB/d  INJ {inj_rate:g} Mscf/d")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.set_ylabel("GOR (scf/stb)")
    ax2.set_xlabel("t (days)")
    ax2.set_title("GOR proxy (Corey + Rs=564): breakthrough check")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_pvt_relperm(p_prod, sg_prod, sg_avg, fname):
    p = SPE1_PVT[:, 0]
    Bo, Bg, Rs = SPE1_PVT[:, 1], SPE1_PVT[:, 2], SPE1_PVT[:, 3]
    sg = np.linspace(0, 0.8, 200)
    kro = np.clip((1 - sg - SOR) / (1 - SOR - SGC), 0, 1) ** 3
    krg = np.clip((sg - SGC) / (1 - SOR - SGC), 0, 1) ** 3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.plot(p, Bo, "g-", label="Bo RB/STB")
    ax1.plot(p, Rs / 1000.0, "m-", label="Rs/1000 scf/stb")
    ax1.axvline(p_prod, color="r", ls="--", label=f"p_prod={p_prod:.0f}")
    ax1.set_xlabel("p (psia)")
    ax1.set_title("SPE-1 PVT (Bo, Rs)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    ax1b = ax1.twinx()
    ax1b.plot(p, Bg * 1000, "c-", alpha=0.6, label="Bg*1000")
    ax1b.set_ylabel("Bg*1000")
    ax2.semilogy(sg, np.maximum(kro, 1e-4), "g-", label="kro")
    ax2.semilogy(sg, np.maximum(krg, 1e-4), "r-", label="krg")
    ax2.axvline(sg_prod, color="r", ls="--", label=f"Sg_prod={sg_prod:.3f}")
    ax2.axvline(sg_avg, color="k", ls=":", label=f"Sg_avg={sg_avg:.3f}")
    ax2.axvline(SGC, color="k", ls="-", alpha=0.4, label="Sgc")
    ax2.set_xlabel("Sg")
    ax2.set_ylabel("kr (log)")
    ax2.set_title("Corey relperm (SPE-1, n=3)")
    ax2.grid(True, alpha=0.3, which="both")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_mass(p, sg, p_i, phi, ts, fname):
    # Initial: Sg=0, p=pi → Ao0=phi/Bo(pi). Current from grid mean.
    Bo_i = float(np.interp(p_i, SPE1_PVT[:, 0], SPE1_PVT[:, 1]))
    Bg_i = float(np.interp(p_i, SPE1_PVT[:, 0], SPE1_PVT[:, 2]))
    Rs_i = 564.0
    Bo = np.interp(np.clip(p, 4000, 9000), SPE1_PVT[:, 0], SPE1_PVT[:, 1])
    Bg = np.interp(np.clip(p, 4000, 9000), SPE1_PVT[:, 0], SPE1_PVT[:, 2])
    So = 1.0 - sg
    Ao = phi * So / Bo
    Ag = phi * (sg / Bg + Rs_i * So / Bo)
    Ao0 = phi * 1.0 / Bo_i
    Ag0 = phi * (0.0 + Rs_i * 1.0 / Bo_i)
    mbe_o = abs(Ao.mean() - Ao0) / max(abs(Ao0), 1e-12) * 100.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=False)
    ax1.hist(p.ravel(), bins=40, color="steelblue", edgecolor="k", alpha=0.7)
    ax1.axvline(p_i, color="k", ls=":", label=f"pi={p_i:.0f}")
    ax1.axvline(p.mean(), color="r", ls="--", label=f"pavg={p.mean():.0f}")
    ax1.set_xlabel("p (psia)")
    ax1.set_title(f"Pressure histogram  MBE_o≈{mbe_o:.2f}% "
                  f"({'UNTRUSTED' if mbe_o > 1.0 else 'OK'})")
    if mbe_o > 1.0:
        ax1.text(0.5, 0.9, "UNTRUSTED: mass error >1%", transform=ax1.transAxes,
                 color="red", fontsize=12, ha="center", weight="bold")
    ax1.legend(fontsize=8)
    ax2.hist(sg.ravel(), bins=np.linspace(0, 0.8, 41), color="darkorange",
             edgecolor="k", alpha=0.7)
    ax2.axvline(sg.mean(), color="r", ls="--", label=f"sgavg={sg.mean():.3f}")
    ax2.set_xlabel("Sg")
    ax2.set_title(f"Saturation histogram  Ao: {Ao0:.4f}→{Ao.mean():.4f}  "
                  f"Ag: {Ag0:.4f}→{Ag.mean():.4f}")
    ax2.legend(fontsize=8)
    if ts is not None:
        # reuse lower panel x for time? keep histograms; time already in 03.
        pass
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


def parse_args(argv):
    a = {"L": 10000.0, "pi": 4800.0, "inj": 10000.0, "prod": 20000.0,
         "tmax": 100.0, "x_inj": 0.05, "y_inj": 0.05, "x_prod": 0.95,
         "y_prod": 0.95, "grid": None, "ts": None, "pinn": None,
         "pinn_ts": None, "phi": 0.2}
    i = 1
    while i < len(argv):
        t = argv[i]
        if t.endswith(".csv") and a["grid"] is None:
            a["grid"] = t
        elif t in ("--ts", "--pinn", "--pinn-ts", "--L", "--pi", "--inj",
                   "--prod", "--tmax", "--x-inj", "--y-inj", "--x-prod",
                   "--y-prod", "--phi") and i + 1 < len(argv):
            k = t[2:].replace("-", "_")
            a[k] = argv[i + 1]
            if k not in ("ts", "pinn", "pinn_ts"):
                a[k] = float(a[k])
            i += 1
        i += 1
    return a


def main():
    a = parse_args(sys.argv)
    if a["grid"] is None:
        a["grid"] = "fdm_2p_results.csv"
    print(f"Grid: {a['grid']}")
    x_nd, y_nd, p, sg = load_grid(a["grid"])
    if sg is None:
        sg = np.zeros_like(p)
    print(f"  {len(x_nd)}x{len(y_nd)}  p {p.min():.0f}-{p.max():.0f} psi  "
          f"Sg {sg.min():.4f}-{sg.max():.4f}")
    ts = load_ts(a["ts"]) if a["ts"] else None
    pinn_ts = load_ts(a["pinn_ts"]) if a["pinn_ts"] else None
    pinn_grid = None
    if a["pinn"]:
        try:
            _, _, pp, ss = load_grid(a["pinn"])
            pinn_grid = (pp, ss)
            print(f"  PINN overlay: p {pp.min():.0f}-{pp.max():.0f} psi")
        except Exception as e:
            print(f"  --pinn load failed: {e}")

    # Well-block values: nearest grid point to wells
    def at_well(field, xw, yw):
        ix = int(np.argmin(np.abs(x_nd - xw)))
        iy = int(np.argmin(np.abs(y_nd - yw)))
        return float(field[iy, ix])

    p_prod = at_well(p, a["x_prod"], a["y_prod"])
    sg_prod = at_well(sg, a["x_prod"], a["y_prod"])

    plot_map_p(x_nd, y_nd, p, a["L"], a["pi"], a["inj"], a["prod"],
               a["x_inj"], a["y_inj"], a["x_prod"], a["y_prod"],
               a["tmax"], "01_map_p.png")
    plot_map_sg(x_nd, y_nd, sg, a["L"], a["inj"], a["prod"],
                a["x_inj"], a["y_inj"], a["x_prod"], a["y_prod"],
                a["tmax"], "02_map_sg.png")
    plot_wells_time(ts, pinn_ts, a["pi"], "03_wells_time.png")
    plot_rates(ts, a["inj"], a["prod"], "04_rates.png")
    plot_pvt_relperm(p_prod, sg_prod, float(sg.mean()), "05_pvt_relperm.png")
    plot_mass(p, sg, a["pi"], a["phi"], ts, "06_mass.png")
    if pinn_grid is not None:
        pp, ss = pinn_grid
        # 07: PINN vs FDM difference map (the money plot for your 2245 vs 3840 gap)
        dp = pp - p
        fig, ax = plt.subplots(figsize=(7.5, 6))
        lim = max(abs(dp.min()), abs(dp.max()), 1.0)
        c = ax.contourf(x_nd * a["L"], y_nd * a["L"], dp, levels=50,
                        cmap="bwr", vmin=-lim, vmax=lim)
        well_markers(ax, a["x_inj"], a["y_inj"], a["x_prod"], a["y_prod"], a["L"])
        ax.set_xlabel("x (ft)")
        ax.set_ylabel("y (ft)")
        ax.set_aspect("equal")
        ax.set_title(f"PINN minus FDM pressure (psi)  mean={dp.mean():.0f} "
                     f"max|.|={lim:.0f}")
        fig.colorbar(c, ax=ax, label="dp (psi)")
        fig.tight_layout()
        fig.savefig("07_pinn_vs_fdm.png", dpi=150)
        plt.close(fig)
        print("  Saved 07_pinn_vs_fdm.png")
    print("\nDone: 01_map_p.png 02_map_sg.png 03_wells_time.png "
          "04_rates.png 05_pvt_relperm.png 06_mass.png")


if __name__ == "__main__":
    main()
