#!/usr/bin/env python3
"""haql interactive chat — AI reservoir engineering assistant."""

from __future__ import annotations

import json, os, subprocess, sys, urllib.error, urllib.request, time, shutil
from pathlib import Path

API_KEY = os.environ.get("HAQL_API_KEY", "")

def detect_provider(key: str):
    if key.startswith("sk-ant-"):
        return "https://api.anthropic.com/v1/messages", "claude-sonnet-4-20250514"
    if key.startswith("sk-or-"):
        return "https://openrouter.ai/api/v1/chat/completions", "anthropic/claude-sonnet-4"
    if key.startswith("gsk_"):
        return "https://api.groq.com/openai/v1/chat/completions", "llama-3.3-70b-versatile"
    if key.startswith("sk-"):
        return "https://api.openai.com/v1/chat/completions", "gpt-4o"
    return "https://api.anthropic.com/v1/messages", "claude-sonnet-4-20250514"

API_URL, MODEL = detect_provider(API_KEY)
is_anthropic = "anthropic" in API_URL

HIST_FILE = Path.home() / ".local" / "share" / "haql" / "history.json"
HERE = Path(__file__).resolve().parent
RAG_DIR = HERE.parent / "rag"
SAMPLE_DIR = HERE / "sample_results"
HAQL_BIN = os.environ.get("HAQL_BIN", str(Path.home() / ".local" / "bin" / "haql-rs"))

# ── Terminal colors ─────────────────────────────────────────────────────────
R = "\033[0m"
B = "\033[1m"
D = "\033[2m"
I = "\033[3m"

# Single accent: deep purple → a refined, professional look
P = "\033[35m"      # primary — purple
BP = "\033[1;35m"   # bold purple
DP = "\033[2;35m"   # dim purple
G = "\033[32m"      # green — success
DG = "\033[2;32m"   # dim green
Y = "\033[33m"      # yellow — warnings
DY = "\033[2;33m"   # dim yellow
C = "\033[36m"      # cyan — secondary
DC = "\033[2;36m"   # dim cyan
W = "\033[37m"      # white
DW = "\033[2;37m"   # dim white (gray)

SYSTEM = "You are haql, a PINN reservoir simulation assistant at haql-rs. 2D two-phase oil-gas, SPE-1 benchmark matches FDM (4801/3840 psi). !read <file>, !run <args>, /rag, /exit. 8 RAG docs. Natural, direct, no fluff."

def load_sample(name: str) -> str:
    p = SAMPLE_DIR / name
    return p.read_text() if p.exists() else ""

SAMPLE_LOSS = load_sample("pinn_loss.csv")
SAMPLE_WELLS = load_sample("well_pressures.csv")

# RAG topic index
RAG_TOPICS = {
    "porosity": "01_petrophysics.md",
    "permeability": "01_petrophysics.md",
    "saturation": "01_petrophysics.md",
    "capillary": "01_petrophysics.md",
    "wettability": "01_petrophysics.md",
    "archie": "01_petrophysics.md",
    "petrophysic": "01_petrophysics.md",
    "resistivity": "01_petrophysics.md",
    "deposition": "02_reservoir_geology.md",
    "sandstone": "02_reservoir_geology.md",
    "carbonate": "02_reservoir_geology.md",
    "facies": "02_reservoir_geology.md",
    "sequence stratigraph": "02_reservoir_geology.md",
    "unconformity": "02_reservoir_geology.md",
    "turbidite": "02_reservoir_geology.md",
    "source rock": "08_basin_petroleum_systems.md",
    "kerogen": "08_basin_petroleum_systems.md",
    "matur": "08_basin_petroleum_systems.md",
    "vitrinite": "08_basin_petroleum_systems.md",
    "basin": "08_basin_petroleum_systems.md",
    "petroleum system": "08_basin_petroleum_systems.md",
    "migration": "08_basin_petroleum_systems.md",
    "seismic": "03_seismic_interpretation.md",
    "avo": "03_seismic_interpretation.md",
    "inversion": "03_seismic_interpretation.md",
    "impedance": "03_seismic_interpretation.md",
    "wavelet": "03_seismic_interpretation.md",
    "migration (seismic": "03_seismic_interpretation.md",
    "well log": "04_well_logging.md",
    "gamma ray": "04_well_logging.md",
    "nmr": "04_well_logging.md",
    "sonic": "04_well_logging.md",
    "density log": "04_well_logging.md",
    "formation test": "04_well_logging.md",
    "geomechan": "05_geomechanics.md",
    "stress": "05_geomechanics.md",
    "fracture": "05_geomechanics.md",
    "wellbore stability": "05_geomechanics.md",
    "compaction": "05_geomechanics.md",
    "subsidence": "05_geomechanics.md",
    "pvt": "06_pvt_fluid_properties.md",
    "bubble point": "06_pvt_fluid_properties.md",
    "dew point": "06_pvt_fluid_properties.md",
    "eos": "06_pvt_fluid_properties.md",
    "equation of state": "06_pvt_fluid_properties.md",
    "phase": "06_pvt_fluid_properties.md",
    "gor": "06_pvt_fluid_properties.md",
    "condensate": "06_pvt_fluid_properties.md",
    "eor": "07_enhanced_oil_recovery.md",
    "enhanced oil": "07_enhanced_oil_recovery.md",
    "waterflood": "07_enhanced_oil_recovery.md",
    "co2": "07_enhanced_oil_recovery.md",
    "surfactant": "07_enhanced_oil_recovery.md",
    "polymer": "07_enhanced_oil_recovery.md",
    "miscible": "07_enhanced_oil_recovery.md",
    "sagd": "07_enhanced_oil_recovery.md",
    "steam": "07_enhanced_oil_recovery.md",
}

def match_rag(query: str) -> list[str]:
    q = query.lower()
    matched = set()
    for keyword, file in RAG_TOPICS.items():
        if keyword in q:
            matched.add(file)
    return sorted(matched)[:2]

def load_rag(files: list[str]) -> str:
    parts = []
    for f in files:
        p = RAG_DIR / f
        if p.exists():
            txt = p.read_text()[:1500]  # keep it short
            parts.append(f"--- {f} ---\n{txt}")
    return "\n\n".join(parts)

def build_headers():
    h = {"Content-Type": "application/json", "User-Agent": "haql-rs/1.0"}
    if is_anthropic:
        h["x-api-key"] = API_KEY
        h["anthropic-version"] = "2023-06-01"
    else:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h

def stream_response(body: dict):
    data = json.dumps(body).encode()
    req = urllib.request.Request(API_URL, data=data, headers=build_headers())
    try:
        resp = urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as e:
        err = e.read().decode(errors="replace")[:300]
        print(f"  {P}error{R} {e.code}: {err}")
        return None

    text = ""
    for raw in resp:
        line = raw.decode(errors="replace").strip()
        if not line or not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue

        if is_anthropic:
            t = obj.get("type", "")
            if t == "content_block_delta":
                delta = obj.get("delta", {})
                if delta.get("type") == "text_delta":
                    txt = delta.get("text", "")
                    text += txt
                    print(txt, end="", flush=True)
            elif t == "message_stop":
                break
        else:
            for choice in obj.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content"):
                    text += delta["content"]
                    print(delta["content"], end="", flush=True)

    print()
    return text

def exec_cmd(user_input: str) -> str | None:
    if user_input.startswith("!read "):
        path = user_input[6:].strip()
        try:
            cwd_path = Path.cwd() / path
            if cwd_path.exists():
                return cwd_path.read_text()[-3000:]
            root_path = HERE.parent / path
            if root_path.exists():
                return root_path.read_text()[-3000:]
            return f"File not found: {path}"
        except Exception as e:
            return f"Error: {e}"
    if user_input.startswith("!run "):
        args = user_input[5:].strip()
        try:
            r = subprocess.run([HAQL_BIN] + args.split(), capture_output=True, text=True, timeout=600)
            return (r.stdout + r.stderr)[-3000:]
        except Exception as e:
            return f"Error: {e}"
    return None

MAX_HISTORY = 20  # keep last N exchanges to cap token usage

def build_body(messages: list):
    recent = messages[-MAX_HISTORY * 2:]  # trim to N exchanges
    body = {"model": MODEL, "max_tokens": 1024, "messages": recent, "stream": True}
    if is_anthropic:
        body["system"] = SYSTEM
    else:
        built = [{"role": "system", "content": SYSTEM}]
        for m in recent:
            entry = {"role": m["role"]}
            content = m.get("content", "")
            if isinstance(content, list):
                entry["content"] = str(content)
            else:
                entry["content"] = content or ""
            built.append(entry)
        body["messages"] = built
    return body

def save_history(msgs: list):
    HIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    HIST_FILE.write_text(json.dumps(msgs[-100:], indent=2))

def load_history() -> list:
    if HIST_FILE.exists():
        try:
            return json.loads(HIST_FILE.read_text())
        except Exception:
            return []
    return []

# ── Spinner ─────────────────────────────────────────────────────────────────
class Spinner:
    def __init__(self):
        self.frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.i = 0

    def spin(self):
        sys.stdout.write(f"\r{P}{self.frames[self.i]}{R}")
        sys.stdout.flush()
        self.i = (self.i + 1) % len(self.frames)

    def done(self):
        sys.stdout.write(f"\r {R}")
        sys.stdout.flush()

# ── Header bar ──────────────────────────────────────────────────────────────
def show_header():
    tw = shutil.get_terminal_size().columns
    sep = DW + "─" * min(tw, 72) + R
    print(f"\n{P}┃{R} {BP}haql-rs{R}  {DW}/{R}  {MODEL}{R}  {DW}─{R}  {DW}{time.strftime('%H:%M')}{R}")
    print(sep)

def show_footer():
    tw = shutil.get_terminal_size().columns
    sep = DW + "─" * min(tw, 72) + R
    print(sep)

# ── Label helpers ───────────────────────────────────────────────────────────
def user_label():
    print(f"\n{P}┃{R} {DW}user{R}")

def haql_label():
    print(f"\n{P}┃{R} {BP}haql-rs{R}")

# ── Rule (thin line) ────────────────────────────────────────────────────────
def rule():
    tw = shutil.get_terminal_size().columns
    print(DW + "─" * min(tw, 72) + R)

# ── Chat message formatting ────────────────────────────────────────────────
def format_message(text: str) -> str:
    return text

def main():
    if not API_KEY:
        print(f"\n{P}error{R} HAQL_API_KEY not set\n  {DW}export HAQL_API_KEY=sk-...{R}\n")
        sys.exit(1)

    show_header()

    HISTORY = load_history()

    while True:
        try:
            user_input = input(f"\n{P}> {R}").strip()
        except (EOFError, KeyboardInterrupt):
            save_history(HISTORY)
            print(f"\n{P}┃{R} {DW}bye{R}\n")
            break

        if not user_input:
            continue

        if user_input == "/exit":
            save_history(HISTORY)
            print(f"\n{P}┃{R} {DW}bye{R}\n")
            break

        if user_input == "/clear":
            HISTORY.clear()
            HIST_FILE.unlink(missing_ok=True)
            print(f"  {DW}cleared{R}")
            continue

        if user_input == "/sample":
            haql_label()
            print(f"  {DW}loss{R}")
            for line in SAMPLE_LOSS.strip().split("\n"):
                print(f"  {DW}{line}{R}")
            print(f"  {DW}wells{R}")
            for line in SAMPLE_WELLS.strip().split("\n"):
                print(f"  {DW}{line}{R}")
            rule()
            continue

        if user_input == "/rag":
            haql_label()
            for f in sorted(RAG_DIR.glob("*.md")):
                rel = f.relative_to(RAG_DIR.parent)
                name = f.stem[3:].replace("_", " ").title()
                print(f"  {name:30s}  {DW}{rel}{R}")
            rule()
            continue

        if user_input == "/license" or user_input.startswith("/license "):
            haql_label()
            # Show HWID and prompt for license
            try:
                hwid = subprocess.check_output([HAQL_BIN, "license", "--hwid"], text=True, timeout=5).strip()
            except Exception:
                import hashlib
                hwid = "unknown"
                try:
                    mid = Path("/etc/machine-id").read_text().strip()[:16]
                    hwid = mid
                except Exception:
                    pass
            print(f"  {DW}HWID (this machine):{R} {hwid}")
            print(f"  {DW}Send HWID to seller for HAQL1. key. Paste key below:{R}")
            try:
                key = input(f"  {P}HAQL1> {R}").strip()
            except (EOFError, KeyboardInterrupt):
                print(f"  {DW}cancelled{R}")
                rule()
                continue
            if not key.startswith("HAQL1."):
                print(f"  {Y}Invalid — must start with HAQL1.{R}")
                rule()
                continue
            # Validate via haql-rs
            try:
                r = subprocess.run([HAQL_BIN, "license", "add"], input=key+"\n", capture_output=True, text=True, timeout=10)
                print(f"  {r.stdout}{r.stderr}")
            except Exception as e:
                # Fallback save directly
                lic_path = Path.home() / ".haql" / "license.key"
                lic_path.parent.mkdir(parents=True, exist_ok=True)
                lic_path.write_text(key.strip()+"\n")
                lic_path.chmod(0o600)
                print(f"  {G}Saved to {lic_path}{R}")
            rule()
            continue

        # Show user label
        user_label()
        print(f"  {user_input}")

        cmd_result = exec_cmd(user_input)
        if cmd_result is not None:
            user_input = f"({user_input})\n```\n{cmd_result}\n```"

        rag_files = match_rag(user_input)
        if rag_files:
            rag_content = load_rag(rag_files)
            user_input = f"{user_input}\n\n[Relevant reference:\n{rag_content}\n]"

        HISTORY.append({"role": "user", "content": user_input})

        # Spinner
        spinner = Spinner()
        spinner.spin()

        body = build_body(HISTORY)
        haql_label()
        text = stream_response(body)

        if text is not None:
            spinner.done()
            rule()
            HISTORY.append({"role": "assistant", "content": text})
            save_history(HISTORY)
        else:
            spinner.done()

if __name__ == "__main__":
    main()
