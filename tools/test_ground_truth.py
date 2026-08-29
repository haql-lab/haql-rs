#!/usr/bin/env python3
"""Ground-truth contract tests — every displayed rate must be traceable to
what the solver was ACTUALLY asked to solve, never to the parsed request.

Locks in:
  1. ScenarioRunner passes BOTH well rates explicitly to the engine
     (no silent fallback to haql-rs built-in defaults).
  2. Chat payload 'numbers' carry solver-echoed inj_rate/prod_rate.
  3. If requested and solved rates ever diverge, the reply discloses it
     and displays the SOLVED value.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Desktop/workspace/haql-copilot"))

from copilot.chat import ChatBrain, _scenario_reply  # noqa: E402
from copilot.reservoir import ReservoirConfig, WellSpec  # noqa: E402
from copilot.runledger import RunLedger  # noqa: E402
from copilot.scenario import ScenarioRunner  # noqa: E402

failures = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global failures
    if cond:
        print(f"ok  {name}")
    else:
        failures += 1
        print(f"FAIL {name}" + (f" — {detail}" if detail else ""))


class SpyEngine:
    """Records every engine.run() call; returns canned PINN output."""

    def __init__(self):
        self.calls: list[dict] = []

    def run(self, **kw) -> dict:
        self.calls.append(kw)
        return {"p_inj_psi": 4700.0, "p_prod_psi": 3900.0,
                "sg_prod": 7.0, "total_loss": 0.01}


def make_config(inj_rate: float = 10000.0, prod_rate: float = 20000.0):
    return ReservoirConfig(
        p_init=4800.0, porosity=0.242, permeability=215.0,
        thickness=100.0, t_max=150.0, eval_time=100.0,
        wells=[
            WellSpec(name="Injector-1", x=0.05, y=0.05,
                     kind="injector", rate=inj_rate),
            WellSpec(name="Producer-1", x=0.95, y=0.95,
                     kind="producer", rate=prod_rate),
        ])


def group_explicit_rates() -> None:
    print("== explicit rate passing ==")
    eng = SpyEngine()
    runner = ScenarioRunner(eng, make_config(), pvt="spe1")

    # Baseline: both rates must be explicit (config-resolved).
    runner.run_baseline(epochs=5, interior=50)
    c = eng.calls[-1]
    check("baseline passes injector_rate explicitly",
          c["injector_rate"] == 10000.0, str(c.get("injector_rate")))
    check("baseline passes producer_rate explicitly",
          c["producer_rate"] == 20000.0, str(c.get("producer_rate")))

    # Single-well what-if: the UNCHANGED well still resolves from config,
    # never from the binary's built-in defaults.
    runner.run_whatif(label="inj 12000", epochs=5, interior=50,
                      injector_rate=12000.0)
    c = eng.calls[-1]
    check("what-if injector=12000 reaches engine",
          c["injector_rate"] == 12000.0, str(c.get("injector_rate")))
    check("unchanged producer resolves from config (not None/default)",
          c["producer_rate"] == 20000.0, str(c.get("producer_rate")))

    # Non-default config proves no default-fallback leakage either way.
    runner2 = ScenarioRunner(eng, make_config(inj_rate=7000.0,
                                              prod_rate=15500.0), pvt="spe1")
    runner2.run_baseline(epochs=5, interior=50)
    c = eng.calls[-1]
    check("non-default baseline rates pass through",
          c["injector_rate"] == 7000.0 and c["producer_rate"] == 15500.0,
          f"{c.get('injector_rate')}/{c.get('producer_rate')}")

    # Result echoes the resolved rates for downstream display.
    wf = runner.run_whatif(label="prod 5000", epochs=5, interior=50,
                           producer_rate=5000.0)
    check("result echoes solved injector rate",
          wf.injector_rate == 10000.0, str(wf.injector_rate))
    check("result echoes solved producer rate",
          wf.producer_rate == 5000.0, str(wf.producer_rate))


BASELINE = {"p_inj_psi": 4801.0, "p_prod_psi": 3840.0, "sg_prod": 8.6,
            "inj_rate": 10000.0, "prod_rate": 20000.0}


def group_payload_contract() -> None:
    print("== chat payload ground truth ==")
    res = {
        "p_inj_psi": 4700.0, "p_prod_psi": 3910.0, "sg_prod": 7.2,
        "train_time_s": 21.0, "total_loss": 0.02,
        "inj_rate": 12000.0, "prod_rate": 20000.0,   # solver-echoed
        "rate": 12000.0, "fdm_ref": {},
    }
    intent = {"well": "injector"}
    reply, numbers = _scenario_reply(intent, dict(res), BASELINE, False)
    check("numbers.inj_rate == solver value",
          numbers["inj_rate"] == 12000.0, str(numbers["inj_rate"]))
    check("numbers.prod_rate == solver value",
          numbers["prod_rate"] == 20000.0, str(numbers["prod_rate"]))
    check("numbers.rate == solver value",
          numbers["rate"] == 12000.0, str(numbers["rate"]))
    check("reply discloses other well's solved rate",
          "20000" in reply.splitlines()[0], reply.splitlines()[0])

    # Divergence guard: parsed request says 12000, solver ran 15000 ->
    # display 15000 AND disclose.
    res_bad = dict(res)
    res_bad["inj_rate"] = 15000.0     # solver truth diverges from request
    res_bad["p_inj_psi"] = 4600.0
    reply2, numbers2 = _scenario_reply(intent, res_bad, BASELINE, False)
    check("divergence: displayed rate follows SOLVER",
          numbers2["rate"] == 15000.0, str(numbers2["rate"]))
    check("divergence: disclosed in reply",
          "ground truth check" in reply2 and "15000" in reply2)


def group_chat_end_to_end() -> None:
    print("== end-to-end through ChatBrain ==")
    eng = SpyEngine()
    ledger = RunLedger("/tmp/haql-gt-runs.jsonl")
    try:
        ledger.path.unlink()
    except OSError:
        pass
    baseline_box = {}
    brain = ChatBrain(
        runner=None, get_baseline=lambda: baseline_box.get("result"),
        rag_bin="/nonexistent", rag_index="/nonexistent",
        ledger=ledger,
        set_baseline=lambda r: baseline_box.__setitem__("result", r))
    from copilot.scenario import ScenarioRunner as SR
    runner = SR(eng, make_config(), pvt="spe1")
    bl = runner.run_baseline(epochs=5, interior=50)
    brain.runner = runner

    out = brain.answer("what if injector rate is 12000 bbl/d?")
    n = out.get("numbers", {})
    check("e2e: solver got inj=12000",
          eng.calls[-1]["injector_rate"] == 12000.0,
          str(eng.calls[-1]["injector_rate"]))
    check("e2e: solver got prod=config (explicit)",
          eng.calls[-1]["producer_rate"] == 20000.0,
          str(eng.calls[-1]["producer_rate"]))
    check("e2e: COMPUTED panel RATE is solver value",
          n.get("rate") == 12000.0, str(n.get("rate")))
    check("e2e: COMPUTED panel shows both well rates",
          n.get("inj_rate") == 12000.0 and n.get("prod_rate") == 20000.0,
          f"{n.get('inj_rate')}/{n.get('prod_rate')}")
    rec = ledger.history(limit=1)[0] if ledger.history(limit=1) else {}
    check("e2e: ledger record carries solved rate pair",
          rec.get("rates", {}).get("inj") == 12000.0
          and rec.get("rates", {}).get("prod") == 20000.0, str(rec.get("rates")))


def main() -> int:
    group_explicit_rates()
    group_payload_contract()
    group_chat_end_to_end()
    print(f"\n{'FAIL' if failures else 'PASS'}: "
          f"{failures} failed" if failures else
          "\nPASS: ground-truth contract holds end-to-end")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
