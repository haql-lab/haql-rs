#!/usr/bin/env python3
"""Run-ledger unit tests — persistence, fingerprint gating, corruption.

Proves the memory guarantees:
  1. append/load round-trip (all fields survive)
  2. corrupt lines are skipped without crashing
  3. find_scenario returns cache hit ONLY on exact well+rate+fingerprint
  4. a stale record from different reservoir settings is flagged (same_config False)
  5. latest_baseline respects fingerprint; any_baseline doesn't
  6. history is newest-first with correct limit
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Desktop/workspace/haql-copilot"))

from copilot.runledger import RunLedger, config_fingerprint  # noqa: E402


def base_results():
    return {"p_inj_psi": 4801.0, "p_prod_psi": 3840.0, "sg_prod": 8.6,
            "total_loss": 0.01, "train_time_s": 42.0}


def main() -> int:
    passed, failed = 0, []

    def check(name: str, cond: bool):
        nonlocal passed
        if cond:
            passed += 1
        else:
            failed.append(name)

    tmp = Path(tempfile.mkdtemp(prefix="haql-ledger-test"))
    path = tmp / "runs.jsonl"

    fp_a = config_fingerprint({"p_init": 4800.0}, "spe1", 20, 150)
    fp_b = config_fingerprint({"p_init": 3400.0}, "spe1", 20, 150)
    check("fingerprints differ across configs", fp_a != fp_b)
    check("fingerprint stable", config_fingerprint(
        {"p_init": 4800.0}, "spe1", 20, 150) == fp_a)

    led = RunLedger(str(path))

    # empty ledger queries are safe
    check("empty latest_baseline", led.latest_baseline() is None)
    check("empty find_scenario", led.find_scenario("injector", 800.0, fp_a) == (None, True))
    check("empty history", led.history(5) == [])

    rec = led.append({
        "kind": "baseline", "well": None, "label": "Baseline",
        "rates": {"inj": 10000.0, "prod": 20000.0},
        "params": {"epochs": 40, "interior": 500},
        "fingerprint": fp_a, "results": base_results(),
        "fdm_ref": {"p_inj_psi": 4801.3, "p_prod_psi": 3840.2, "sg": 0.086},
    })
    check("run_id assigned", bool(rec.get("run_id")))
    check("ts assigned", rec.get("ts", "").endswith("Z"))

    led.append({
        "kind": "whatif", "well": "injector", "label": "injector 800",
        "rates": {"inj": 800.0, "prod": 20000.0},
        "params": {"epochs": 20, "interior": 150},
        "fingerprint": fp_a, "results": {**base_results(), "p_inj_psi": 4932.0},
        "fdm_ref": {},
    })

    # corruption tolerance: append garbage lines directly
    with open(path, "a") as f:
        f.write("{not json at all\n")
        f.write('{"run_id": "x"}\n')  # missing results key -> rejected

    led2 = RunLedger(str(path))
    check("reload survives corruption", len(led2.history(100)) == 2)
    check("corrupt counted", led2.stats()["corrupt_lines"] == 2)

    # round-trip fidelity
    hist = led2.history(10)
    r0 = hist[0]  # whatif (newest first)
    r1 = hist[1]  # baseline
    check("newest first", r0["kind"] == "whatif" and r1["kind"] == "baseline")
    check("fdm_ref round-trip",
          abs(r1["fdm_ref"]["sg"] - 0.086) < 1e-12)
    check("rates round-trip", r0["rates"]["inj"] == 800.0)

    # scenario lookup: exact match
    rec_hit, same = led2.find_scenario("injector", 800.0, fp_a)
    check("exact scenario hit", rec_hit is not None and same)

    # same rate, DIFFERENT config -> record found but must be disclosed
    rec_stale, same_stale = led2.find_scenario("injector", 800.0, fp_b)
    check("stale-config detected",
          rec_stale is not None and same_stale is False)

    # no record for unknown rate
    rec_none, _ = led2.find_scenario("producer", 12345.0, fp_a)
    check("unknown rate miss", rec_none is None)

    # baseline fingerprinting
    check("baseline fp match", led2.latest_baseline(fp_a) is not None)
    check("baseline fp mismatch", led2.latest_baseline(fp_b) is None)
    check("any_baseline ignores fp", led2.any_baseline() is not None)

    # both-rates lookup + single/both cross-matching semantics
    led2.append({
        "kind": "whatif", "well": "both", "label": "inj 5000/prod 20000",
        "rates": {"inj": 5000.0, "prod": 20000.0},
        "params": {"epochs": 20, "interior": 150},
        "fingerprint": fp_a,
        "results": {**base_results(), "p_inj_psi": 4866.0}, "fdm_ref": {},
    })
    rec_both, same_both = led2.find_scenario_rates(5000.0, 20000.0, fp_a)
    check("both-rate hit", rec_both is not None and same_both)
    miss_both, _ = led2.find_scenario_rates(5000.0, 19999.0, fp_a)
    check("both-rate near-miss rejected", miss_both is None)

    print(f"PASS {passed}/{passed + len(failed)}")
    if failed:
        for f in failed:
            print(f"FAIL: {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
