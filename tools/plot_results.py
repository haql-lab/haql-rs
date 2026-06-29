#!/usr/bin/env python3
"""Haql — visualize 2-D pressure/saturation fields from CSV.

Usage:
  python3 tools/plot_results.py fdm_2p_results.csv [--save]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_csv(path):
    data = np.genfromtxt(path, delimiter=",", skip_header=1, names=True)
    xs = data["x"]
    ys = data["y"]
    nx = len(np.unique(xs))
    ny = len(np.unique(ys))
    p = data["p_psi"].reshape(nx, ny).T
    sg = data.get("Sg")
    if sg is not None:
        sg = sg.reshape(nx, ny).T
    return xs[:nx], ys[:ny], p, sg

def plot_field(x, y, z, title, label, cmap, fname):
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    c = ax.contourf(x, y, z, levels=50, cmap=cmap)
    ax.contour(x, y, z, levels=10, colors="k", linewidths=0.5, alpha=0.3)
    ax.set_xlabel("x (non-dim)")
    ax.set_ylabel("y (non-dim)")
    ax.set_title(title)
    ax.set_aspect("equal")
    cbar = fig.colorbar(c, ax=ax, label=label)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print(f"  Saved {fname}")
    plt.close(fig)

def plot_diagonal(x, y, p, sg, fname):
    p_diag = np.diag(p)
    sg_diag = np.diag(sg) if sg is not None else None
    diag_x = np.linspace(0, 1, len(p_diag))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(diag_x, p_diag, "b-", linewidth=2)
    ax1.set_ylabel("p (psi)")
    ax1.set_title("Pressure along diagonal (injector → producer)")
    ax1.grid(True, alpha=0.3)

    if sg_diag is not None:
        ax2.plot(diag_x, sg_diag, "r-", linewidth=2)
        ax2.set_ylabel("Sg (gas saturation)")
        ax2.set_xlabel("x = y (non-dim)")
        ax2.set_title("Gas saturation along diagonal")
        ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print(f"  Saved {fname}")
    plt.close(fig)

def main():
    save = "--save" in sys.argv or len(sys.argv) > 1
    if not save:
        print("Usage: python3 tools/plot_results.py <csv> [--save]")
        return

    # Find CSV — use the first non-flag arg
    csv_path = None
    for a in sys.argv[1:]:
        if a.endswith(".csv"):
            csv_path = a
            break
    if csv_path is None:
        print("No CSV file specified; looking for fdm_2p_results.csv in CWD")
        try:
            x, y, p, sg = load_csv("fdm_2p_results.csv")
        except FileNotFoundError:
            print("fdm_2p_results.csv not found. Usage: plot_results.py <csv>")
            return
    else:
        x, y, p, sg = load_csv(csv_path)

    print(f"Loaded {len(x)}x{len(y)} grid from {csv_path or 'fdm_2p_results.csv'}")
    print(f"  Pressure: {p.min():.0f} - {p.max():.0f} psi")
    if sg is not None:
        print(f"  Sg: {sg.min():.4f} - {sg.max():.4f}")

    plot_field(x, y, p, "Pressure (psi)", "p (psi)", "viridis", "pressure_contour.png")
    if sg is not None:
        plot_field(x, y, sg, "Gas Saturation Sg", "Sg", "plasma", "saturation_contour.png")
    plot_diagonal(x, y, p, sg, "diagonal_profile.png")
    print("\nDone. Files:")
    print("  pressure_contour.png")
    if sg is not None:
        print("  saturation_contour.png")
    print("  diagonal_profile.png")

if __name__ == "__main__":
    main()
