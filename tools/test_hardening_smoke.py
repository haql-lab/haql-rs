#!/usr/bin/env python3
"""Hardening smoke tests — valid and malformed inputs should behave correctly."""
import subprocess, pathlib, sys, os, tempfile, json, shutil

BIN = pathlib.Path(__file__).parent.parent / "build" / "src" / "haql-rs"
# Fallback to /tmp build if not found
if not BIN.exists():
    BIN = pathlib.Path("/tmp/haql_build_test/src/haql-rs")
if not BIN.exists():
    BIN = pathlib.Path("/tmp/haql_sanitize/src/haql-rs")
if not BIN.exists():
    print(f"SKIP: binary not found at {BIN}")
    sys.exit(0)

def run(*args):
    cmd = [str(BIN)] + list(args)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return result

def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name} {detail}")
    return condition

ok = True
# Valid: help
r = run("--help")
ok &= check("help exits 0", r.returncode==0)
ok &= check("help contains Usage", "Usage" in r.stderr or "Usage" in r.stdout)

# Valid: status
r = run("status")
ok &= check("status exits 0", r.returncode==0)

# Valid: license --hwid
r = run("license", "--hwid")
ok &= check("license --hwid exits 0", r.returncode==0)
ok &= check("hwid is 16 hex", len(r.stdout.strip())==16 and all(c in "0123456789abcdef" for c in r.stdout.strip().lower()))

# Valid: run small epochs (requires license but we test parse only? It will fail 77 if no license, but should not crash)
# Use --help for run to avoid license gate
r = run("run", "--help")
ok &= check("run --help exits 0", r.returncode==0)

# Malformed: interior out of range should exit 2, not crash
r = run("run", "--epochs", "1", "-n", "999999", "--quiet")
ok &= check("reject interior 999999 with exit 2", r.returncode==2, f"got {r.returncode}")

# Malformed: phi out of range
r = run("run", "--phi", "5.0", "--epochs", "1")
ok &= check("reject phi 5.0", r.returncode==2)

# Malformed: path traversal
r = run("run", "--perm-map", "../../etc/passwd", "--epochs", "1")
ok &= check("reject traversal", r.returncode==2)

# Malformed: invalid CSV injection
with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
    f.write("1,2,abc\n")
    bad = f.name
r = run("run", "--perm-map", bad, "--epochs", "1")
ok &= check("reject malformed CSV abc", r.returncode!=0)
os.unlink(bad)

with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
    f.write("1,2,3; rm -rf /\n")
    inj = f.name
r = run("run", "--perm-map", inj, "--epochs", "1")
ok &= check("reject injection", r.returncode!=0)
os.unlink(inj)

# Oversized CSV: too many rows
with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
    for _ in range(100001):
        f.write("1,2,3\n")
    huge = f.name
r = run("run", "--perm-map", huge, "--epochs", "1")
ok &= check("reject huge CSV", r.returncode!=0)
os.unlink(huge)

# Invalid grid
r = run("run", "--grid", "999", "--epochs", "1")
ok &= check("reject grid 999", r.returncode==2)

# Unknown flag
r = run("run", "--unknown-flag", "123")
ok &= check("reject unknown flag", r.returncode==2)

# Valid perm-map: use real spe10 file
spe10 = pathlib.Path(__file__).parent.parent / "spe10_layer42_51x51.csv"
if spe10.exists():
    # This will hit license gate (77) if no license, but should not crash with 139 etc.
    r = run("run", "--perm-map", str(spe10), "--epochs", "1", "-n", "300", "--quiet")
    # Either 0 (if licensed) or 77 (no license) is ok, but not 2 or crash
    ok &= check("valid spe10 perm-map not crash", r.returncode in (0,77,1), f"got {r.returncode}")

if ok:
    print("\nAll hardening smoke tests PASS")
    sys.exit(0)
else:
    print("\nSome smoke tests FAIL")
    sys.exit(1)
