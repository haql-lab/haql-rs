#!/usr/bin/env python3
"""PUNQ-S3 studio test — end-to-end pipeline.

1. import the ECLIPSE deck (tools/import_eclipse.py) -> punq_s3.yaml + report
2. run the FDM reference with PUNQ-derived properties/PVT/well positions
3. train the PINN with the same setup, hard-constrained to FDM well targets
4. print an honest comparison

Usage:
    python3 tools/punq_demo.py [--epochs N] [--interior N] [--well PRO-1]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HAQL = Path(__file__).resolve().parent.parent

_LICENSE_FILES = [Path.home() / ".haql" / "license.key"]


def _ensure_license():
    if os.environ.get("HAQL_LICENSE"):
        return
    for f in _LICENSE_FILES:
        if f.exists():
            os.environ["HAQL_LICENSE"] = f.read_text().strip()
            return
    raise SystemExit("No HAQL license found (set HAQL_LICENSE or ~/.haql/license.key)")
sys.path.insert(0, str(HAQL / "tools"))
sys.path.insert(0, str(HAQL.parent / "haql-copilot"))

from copilot.engine import HaqlEngine            # noqa: E402
from copilot.reservoir import ReservoirConfig    # noqa: E402
from copilot.scenario import ScenarioRunner      # noqa: E402
from import_eclipse import Deck, make_yaml, make_pvt_csv, report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", type=Path, default=HAQL / "punq_s3.DATA")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--interior", type=int, default=400)
    ap.add_argument("--well", type=str, default="PRO-1",
                    help="producer well for the 2-well pair")
    args = ap.parse_args()

    # ── 1. import ────────────────────────────────────────────────────
    deck = Deck(args.deck)
    deck.parse()
    print(report(deck))
    p_init = deck.equil.get("datum_press_bar", 0.0) * 14.5038
    yaml_path = make_yaml(deck, HAQL / "punq_s3.yaml", p_init, 0.21, 215.0, 256.0)
    make_pvt_csv(deck, HAQL / "punq_pvt.csv")
    print(f"Imported deck -> {yaml_path}")

    config = ReservoirConfig.from_yaml(yaml_path)
    producers = [w for w in config.wells if w.kind == "producer"]
    prod = next((w for w in producers if w.name == args.well), producers[0])
    injector = next(w for w in config.wells if w.kind == "injector")
    print(f"Pair: {injector.name} ({injector.x:.3f},{injector.y:.3f}) "
          f"-> {prod.name} ({prod.x:.3f},{prod.y:.3f})")
    # reorder so wells[0]=injector, wells[1]=producer for the runner
    config.wells = [injector, prod]

    _ensure_license()

    # ── 2. FDM reference ─────────────────────────────────────────────
    from copilot.scenario import fdm_well_targets
    t0 = time.time()
    targets = fdm_well_targets(injector.rate, prod.rate,
                               grid=51, config=config, pvt="punq")
    print(f"\nFDM reference ({time.time()-t0:.1f}s): {targets}")

    # ── 3. PINN ──────────────────────────────────────────────────────
    runner = ScenarioRunner(HaqlEngine(), config, pvt="punq")
    print(f"\nTraining PINN ({args.epochs} epochs, {args.interior} interior)...")
    t0 = time.time()
    res = runner.run_baseline(epochs=args.epochs, interior=args.interior)
    print(f"PINN done in {time.time()-t0:.1f}s")

    # ── 4. verdict ───────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print(f"{'':<18}{'FDM':>12}{'PINN':>12}")
    print(f"{'Injector psi':<18}{targets['target_inj_psi']:>12.1f}{res.p_inj_psi:>12.1f}")
    print(f"{'Producer psi':<18}{targets['target_prod_psi']:>12.1f}{res.p_prod_psi:>12.1f}")
    print(f"{'Sg producer':<18}{targets['target_sg']*100:>11.1f}%{res.sg_prod*100:>11.1f}%")
    print(f"{'Total loss':<18}{'':>12}{res.total_loss:>12.4f}")
    print("=" * 62)
    print("Limits (from report above): 2D slice, 1+1 well pair, no aquifer"
          "\nmodel, no gravity; PUNQS3.PRP/GEO include files not provided.")
    return 0


if __name__ == "__main__":
    sys.exit(main())