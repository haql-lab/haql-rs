#!/usr/bin/env python3
"""ECLIPSE-style deck importer for the haql studio.

Parses a subset of the ECLIPSE data-file format used by benchmark decks
(PUNQ-S3 style): RUNSPEC, GRID, PROPS, REGIONS, SOLUTION, SUMMARY,
SCHEDULE. Extracts everything the haql 2D two-phase engine can consume,
converts METRIC deck units to the engine's FIELD units, and emits:

  * a human-readable dataset report (stdout / --out report)
  * punq_s3.yaml  — ReservoirConfig for the studio brain
  * punq_pvt.csv  — PVT table in engine units (psia, RB/STB, RB/scf,
                    scf/STB, cp)

Known engine limits are reported explicitly, not silently glossed over:
  2D areal, single injector + single producer pair, no aquifer model,
  no corner-point geometry (INCLUDE files PUNQS3.PRP / PUNQS3.GEO are
  NOT part of the deck text).
"""
import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

BAR_TO_PSI = 14.5038
M_TO_FT = 3.28084
M3D_TO_STBD = 6.28981
M3_TO_FT3 = 35.3147
BBL_PER_M3 = 6.28981
SM3_TO_SCF = 35.3147
KG_M3_TO_LB_FT3 = 0.062428


@dataclass
class GridInfo:
    nx: int = 0
    ny: int = 0
    nz: int = 0


@dataclass
class WellInfo:
    name: str
    group: str
    i: int
    j: int
    depth_m: float = 0.0
    completions: List[Tuple[int, int, float, float]] = field(default_factory=list)  # (k1,k2,rw,skin)


@dataclass
class ScheduleEvent:
    date: str = ""
    day: float = 0.0
    orat_m3d: float = 0.0
    note: str = ""


class Deck:
    def __init__(self, path: Path):
        self.path = path
        self.units = "METRIC"
        self.grid = GridInfo()
        self.wells: List[WellInfo] = []
        self.equil: dict = {}
        self.aquifers: dict = {}
        self.poro_mult = 1.0
        self.perm_mult = {"PERMX": 1.0, "PERMY": 1.0, "PERMZ": 1.0}
        self.multx = self.multy = self.multz = 1.0
        self.pvto: List[List[float]] = []
        self.pvdg: List[List[float]] = []
        self.pvtw: List[float] = []
        self.density: List[float] = []
        self.rock: List[float] = []
        self.swfn: List[List[float]] = []
        self.sof3: List[List[float]] = []
        self.sgfn: List[List[float]] = []
        self.schedule: List[ScheduleEvent] = []
        self.stone1 = False
        self.include_files: List[str] = []

    _KW_RE = re.compile(r"^[A-Z][A-Z0-9*]{1,14}$")

    def _looks_like_keyword(self, tok: str) -> bool:
        return bool(self._KW_RE.match(tok))

    def parse(self):
        text = self.path.read_text(errors="replace")
        lines = [re.sub(r"--.*$", "", ln).strip() for ln in text.splitlines()]
        n = len(lines)

        # Candidate keyword set: uppercase tokens appearing as the first
        # token of any line (quoted strings and '='-banner lines excluded).
        keywords = set()
        for ln in lines:
            if not ln:
                continue
            tok = ln.split()[0]
            if self._looks_like_keyword(tok):
                keywords.add(tok)

        i = 0
        while i < n:
            ln = lines[i]
            if not ln:
                i += 1
                continue
            if ln == "/":
                i += 1
                continue
            kw = ln.split()[0].upper()
            i += 1
            rows: List[List[str]] = []
            while i < n:
                l2 = lines[i]
                if not l2:
                    i += 1
                    continue
                if l2 == "/" or l2.startswith("/"):
                    i += 1
                    break
                if l2.split()[0] in keywords:
                    break  # next keyword starts a new section
                if "/" in l2:
                    pre, _, _ = l2.partition("/")
                    if pre.strip():
                        rows.append(pre.split())
                    i += 1
                    continue
                rows.append(l2.split())
                i += 1
            self._keyword(kw, rows)
        if not self.grid.nx:
            # some decks specify '=' lines like "19    28      5 /"
            m = re.search(r"(\d+)\s+(\d+)\s+(\d+)", text)
            if m:
                self.grid.nx, self.grid.ny, self.grid.nz = map(int, m.groups())

    @staticmethod
    def _num(row, c, default=0.0):
        try:
            return float(row[c])
        except (IndexError, ValueError):
            return default

    def _keyword(self, kw: str, rows: List[List[str]]):
        if kw in ("RUNSPEC", "GRID", "PROPS", "REGIONS", "SOLUTION",
                  "SUMMARY", "SCHEDULE", "MESSAGES", "NOECHO", "ECHO",
                  "INIT", "END", "EOF", "STONE1", "EXCEL", "RUNSUM",
                  "SEPARATE", "TIMESTEP", "RPTSOL", "DRSDT"):
            if kw == "STONE1":
                self.stone1 = True
            return
        if kw == "INCLUDE":
            for r in rows:
                f = " ".join(r).strip("'\" ")
                if f:
                    self.include_files.append(f)
        elif kw == "NDIVIX":
            self.grid.nx = int(self._num(rows[0], 0))
        elif kw == "NDIVIY":
            self.grid.ny = int(self._num(rows[0], 0))
        elif kw == "NDIVIZ":
            self.grid.nz = int(self._num(rows[0], 0))
        elif kw == "WELSPECS":
            for r in rows:
                if len(r) < 5:
                    continue
                name = r[0].strip("'\"")
                grp = r[1].strip("'\"")
                try:
                    wi, wj = int(float(r[2])), int(float(r[3]))
                except ValueError:
                    continue
                depth = self._num(r, 4)
                self.wells.append(WellInfo(name, grp, wi, wj, depth))
        elif kw == "COMPDAT":
            for r in rows:
                if len(r) < 5:
                    continue
                name = r[0].strip("'\"")
                try:
                    wi, wj = int(float(r[1])), int(float(r[2]))
                    k1, k2 = int(float(r[3])), int(float(r[4]))
                except ValueError:
                    continue
                rw = self._num(r, 7) or 0.0
                skin = self._num(r, 9)
                for w in self.wells:
                    if w.name == name and (w.i, w.j) == (wi, wj):
                        w.completions.append((k1, k2, rw, skin))
        elif kw == "EQUIL":
            if rows:
                self.equil = {
                    "datum_depth_m": self._num(rows[0], 0),
                    "datum_press_bar": self._num(rows[0], 1),
                    "owc_depth_m": self._num(rows[0], 2),
                    "goc_depth_m": self._num(rows[0], 4),
                }
        elif kw in ("AQUCT", "AQUANCON"):
            self.aquifers.setdefault(kw, []).append(rows)
        elif kw == "MULTIPLY":
            for r in rows:
                if len(r) >= 2:
                    key = r[0].strip("'\"")
                    val = self._num(r, 1)
                    if key in self.perm_mult:
                        self.perm_mult[key] *= val
                    elif key == "PORO":
                        self.poro_mult *= val
        elif kw == "MULTX":
            self.multx = self._num(rows[0], 0) if rows else 1.0
        elif kw == "MULTY":
            self.multy = self._num(rows[0], 0) if rows else 1.0
        elif kw == "MULTZ":
            self.multz = self._num(rows[0], 0) if rows else 1.0
        elif kw == "PVTO":
            r = 0
            while r < len(rows):
                line = rows[r]
                if not line:
                    r += 1
                    continue
                try:
                    rs = float(line[0])
                    p = float(line[1])
                    bo = float(line[2])
                    muo = float(line[3])
                except (ValueError, IndexError):
                    r += 1
                    continue
                self.pvto.append([rs, p, bo, muo])
                r += 1
                while r < len(rows) and len(rows[r]) >= 3 and \
                        not self._looks_like_new_pvto(rows[r]):
                    self.pvto.append([rs, float(rows[r][0]), float(rows[r][1]),
                                      float(rows[r][2])])
                    r += 1
        elif kw == "PVDG":
            for r in rows:
                if len(r) >= 3:
                    self.pvdg.append([float(r[0]), float(r[1]), float(r[2])])
        elif kw == "PVTW":
            if rows:
                self.pvtw = [self._num(rows[0], c) for c in range(5)]
        elif kw == "DENSITY":
            if rows:
                self.density = [self._num(rows[0], c) for c in range(3)]
        elif kw == "ROCK":
            if rows:
                self.rock = [self._num(rows[0], c) for c in range(2)]
        elif kw in ("SWFN", "SOF3", "SGFN"):
            tbl = getattr(self, kw.lower())
            for r in rows:
                if len(r) >= 2:
                    tbl.append([float(x) for x in r[:3]])
        elif kw == "WELTARG":
            for r in rows:
                if len(r) >= 3 and r[1].strip("'\"") == "ORAT":
                    name = r[0].strip("'\"")
                    rate = self._num(r, 2)
                    if self.schedule:
                        self.schedule[-1].orat_m3d = rate
                        self.schedule[-1].note = f"{name} ORAT={rate}"
        elif kw == "DATES":
            if rows:
                d = rows[0]
                try:
                    day = int(float(d[0]))
                    mon = d[1].strip("'\"")
                    yr = int(float(d[2]))
                except (ValueError, IndexError):
                    return
                self.schedule.append(ScheduleEvent(
                    date=f"{day:02d}-{mon}-{yr}", day=self._date_to_days(day, mon, yr)))
        elif kw == "TSTEP":
            if rows and rows[0]:
                self.schedule.append(ScheduleEvent(
                    day=self.schedule[-1].day + float(rows[0][0]) if self.schedule else float(rows[0][0]),
                    note=f"TSTEP {rows[0][0]}"))

    @staticmethod
    def _date_to_days(day: int, mon: str, yr: int) -> float:
        months = {"JAN": 0, "FEB": 31, "MAR": 59, "APR": 90, "MAY": 120,
                  "JUN": 151, "JUL": 181, "AUG": 212, "SEP": 243,
                  "OCT": 273, "NOV": 304, "DEC": 334}
        return float((yr - 1967) * 365 + months.get(mon.upper(), 0) + day - 1)

    def _looks_like_new_pvto(self, row) -> bool:
        # a new PVTO record starts with Rs P Bo muo (4+ cols, Rs>=0 and P<500)
        if len(row) < 4:
            return True
        try:
            return float(row[1]) < float(row[0]) * 10 and float(row[1]) < 1000
        except ValueError:
            return True


# ── conversions ───────────────────────────────────────────────────────

def pvt_table_field_units(deck: Deck) -> List[Tuple[float, float, float, float, float, float]]:
    """Rows: (p_psia, Bo_RBSTB, Bg_RBscf, Rs_scfSTB, muo_cp, mug_cp)."""
    pvdg = {p: (bg, mug) for p, bg, mug in deck.pvdg}
    rows = []
    for rs, p, bo, muo in deck.pvto:
        p_psi = p * BAR_TO_PSI
        rs_scf = rs * (SM3_TO_SCF / BBL_PER_M3)  # m3/m3 -> scf/STB
        bg, mug = pvdg.get(p, (0.005, 0.012))
        bg_rbscf = bg * (BBL_PER_M3 / SM3_TO_SCF)  # rm3/sm3 -> RB/scf
        rows.append((p_psi, bo, bg_rbscf, rs_scf, muo, mug))
    rows.sort(key=lambda r: r[0])
    return rows


def make_yaml(deck: Deck, out: Path, p_init_psi: float, phi: float,
              k_md: float, h_ft: float) -> str:
    def coord(i: int, j: int) -> Tuple[float, float]:
        return round((i - 0.5) / deck.grid.nx, 3), round((j - 0.5) / deck.grid.ny, 3)

    lines = [
        f"# PUNQ-S3 imported from {deck.path.name}",
        "# Units: p psia, k md, h ft, rates STB/day (oil) / Mscf/day (gas)",
        f"p_init: {p_init_psi:.1f}",
        f"porosity: {phi}",
        f"permeability: {k_md}",
        f"thickness: {h_ft}",
        "t_max: 365.0",
        "eval_time: 365.0",
        "wells:",
    ]
    # aquifer-edge proxy injector (engine has no aquifer model)
    xa, ya = coord(10, deck.grid.ny)
    lines.append(f"  - name: Aquifer-1-proxy\n    x: {xa}\n    y: {ya}\n"
                 f"    kind: injector\n    rate: 500.0")
    for w in deck.wells:
        x, y = coord(w.i, w.j)
        lines.append(f"  - name: {w.name}\n    x: {x}\n    y: {y}\n"
                     f"    kind: producer\n    rate: 629.0")
    out.write_text("\n".join(lines) + "\n")
    return str(out)


def make_pvt_csv(deck: Deck, out: Path) -> str:
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p_psia", "Bo_RB_STB", "Bg_RB_scf", "Rs_scf_STB",
                    "muo_cp", "mug_cp"])
        for row in pvt_table_field_units(deck):
            w.writerow([f"{v:.6g}" for v in row])
    return str(out)


# ── report ────────────────────────────────────────────────────────────

def report(deck: Deck) -> str:
    L: List[str] = []
    a = L.append
    a(f"╔═══════════════════════════════════════════════════════════╗")
    a(f"║  ECLIPSE deck import report — {deck.path.name}")
    a(f"╚═══════════════════════════════════════════════════════════╝")
    a(f"Units convention : {deck.units}")
    a(f"Grid             : {deck.grid.nx} × {deck.grid.ny} × {deck.grid.nz}"
      f"  ({deck.grid.nx * deck.grid.ny * deck.grid.nz} cells)")
    a(f"3-phase option   : {'STONE1' if deck.stone1 else 'none'}")
    if deck.equil:
        eq = deck.equil
        a(f"EQUIL            : datum {eq['datum_depth_m']:.0f} m @ "
          f"{eq['datum_press_bar']:.2f} bar ({eq['datum_press_bar'] * BAR_TO_PSI:.1f} psia),"
          f" OWC {eq['owc_depth_m']:.0f} m, GOC {eq['goc_depth_m']:.0f} m")
    if deck.aquifers:
        nct = sum(len(r) for r in deck.aquifers.get("AQUCT", []))
        ncon = sum(len(r) for r in deck.aquifers.get("AQUANCON", []))
        a(f"Aquifers         : {nct} analytic aquifers (AQUCT), "
          f"{ncon} AQUANCON connection faces")
    a(f"INCLUDE files    : {', '.join(deck.include_files) or 'none'}"
      f"  ← NOT part of pasted deck text (PORO/PERM/geometry!)")
    a(f"Rock comp.       : {deck.rock}")
    a(f"PVT              : {len(deck.pvto)} PVTO points, {len(deck.pvdg)} PVDG points"
      f", PVTW {deck.pvtw[:2]}")
    if deck.density:
        a(f"Density          : oil {deck.density[0]} kg/m3"
          f" ({deck.density[0] * KG_M3_TO_LB_FT3:.1f} lb/ft3),"
          f" water {deck.density[1]}, gas {deck.density[2]}")
    a(f"Relperm tables   : SWFN {len(deck.swfn)}, SOF3 {len(deck.sof3)},"
      f" SGFN {len(deck.sgfn)} rows")
    a(f"Multipliers      : PERMX×{deck.perm_mult['PERMX']:.3f}"
      f" PERMY×{deck.perm_mult['PERMY']:.3f}"
      f" PERMZ×{deck.perm_mult['PERMZ']:.3f} PORO×{deck.poro_mult:.3f}"
      f" | MULTX {deck.multx} MULTY {deck.multy} MULTZ {deck.multz}")
    a("")
    a(f"{'Well':<8} {'I':>3} {'J':>3} {'top depth m':>11} {'completions':>12}")
    for w in deck.wells:
        comp = ",".join(f"{k1}-{k2}" for k1, k2, _, _ in w.completions) or "-"
        a(f"{w.name:<8} {w.i:>3} {w.j:>3} {w.depth_m:>11.1f} {comp:>12}")
    if deck.schedule:
        a("")
        a(f"{'date':<12} {'day':>6} {'ORAT m3/d':>10}  note")
        for s in deck.schedule[:40]:
            a(f"{s.date:<12} {s.day:>6.0f} {s.orat_m3d:>10.1f}  {s.note}")
        if len(deck.schedule) > 40:
            a(f"… {len(deck.schedule) - 40} more schedule events")
        phases = {}
        for s in deck.schedule:
            if s.note.startswith("PRO"):
                phases.setdefault(s.orat_m3d, 0)
                phases[s.orat_m3d] += 1
        a(f"Schedule phases  : " + ", ".join(
            f"{k} m3/d ×{v}" for k, v in sorted(phases.items(), reverse=True)))
    a("")
    a("Engine mapping (honest limits):")
    a("  · 2D areal slice — 3D corner-point geometry (PUNQS3.GEO) ignored")
    a("  · 1 injector + 1 producer pair — 6 producers mapped, engine runs pairs")
    a("  · no aquifer model — edge 'Aquifer-1-proxy' injector stands in")
    a("  · no equilibrium/gravity — uniform p_init from EQUIL datum")
    a("  · SPE-1 PVT replaced by converted PUNQ PVTO/PVDG table")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("deck", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--p-init-psi", type=float, default=0.0,
                    help="override EQUIL datum pressure (psia)")
    ap.add_argument("--porosity", type=float, default=0.21)
    ap.add_argument("--perm", type=float, default=215.0)
    ap.add_argument("--thick-ft", type=float, default=256.0)
    args = ap.parse_args()

    deck = Deck(args.deck)
    deck.parse()

    p_init = args.p_init_psi or deck.equil.get("datum_press_bar", 0.0) * BAR_TO_PSI
    yaml_path = make_yaml(deck, args.out_dir / "punq_s3.yaml",
                          p_init, args.porosity, args.perm, args.thick_ft)
    csv_path = make_pvt_csv(deck, args.out_dir / "punq_pvt.csv")
    print(report(deck))
    print(f"\nWrote: {yaml_path}")
    print(f"       {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())