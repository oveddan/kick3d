"""Keeps scene/kick.json up to date while the marking run (mark_sequence.py) is still writing experiments/first_kick/sequence/raw. Read-only on experiments/first_kick/sequence/raw; never starts the run, never
asks for a key.   uv run -q python experiments/first_kick/sequence/watch_fit.py [--once] [--min-new 24] [--poll 60]
Writes scene/kick.json (and runs scene/build.py) as soon as live, side and front are covered at every marked offset by at least one model, then again whenever
24 or more new answers have arrived, and a last time when the run has ended. A model is used only once it covers live, side and front at every offset (otherwise the
voting would change from frame to frame). Decisions are not used (off) until the decision step has been checked."""
import json, subprocess, sys, time
from pathlib import Path
from seqcommon import *
RAW = SEQ / "raw"; opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
MIN_NEW, POLL = int(opt("--min-new", 24)), int(opt("--poll", 60))


def coverage():
    cov = {}
    for f in RAW.glob("*__*__*__*.json"):
        try: m, v, k, rot = f.stem.split("__")
        except ValueError: continue
        cov.setdefault(m, set()).add((v, int(k)))
    need = {(v, k) for v in ("live", "side", "front") for k in OFFSETS}
    return [m for m in ("argon", "sol", "astra") if m in cov and need <= cov[m]], sum(len(list(RAW.glob("*.json"))) for _ in [0])


def running():
    return subprocess.run(["pgrep", "-f", "mark_sequence.py all"], capture_output=True).returncode == 0


def refit(models):
    cmd = ["uv", "run", "-q", "--project", str(ROOT), "python", str(SEQ / "fit.py"), "--models", ",".join(models), "--out", str(ROOT / "scene/kick.json"), "--report", str(SEQ / "kick_report.json")]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    print(time.strftime("%H:%M:%S"), "fit", models, "exit", r.returncode, r.stdout.strip().splitlines()[-1:] if r.stdout else r.stderr[-300:], flush=True)
    if r.returncode == 0:
        b = subprocess.run(["python3", str(ROOT / "scene/build.py")], cwd=str(ROOT), capture_output=True, text=True); print("  build.py exit", b.returncode, flush=True)
    return r.returncode == 0


last_n, last_models, final_done = -10 ** 9, None, False
while True:
    models, n = coverage(); run = running()
    if models and (n >= last_n + MIN_NEW or models != last_models or (not run and not final_done)):
        try:
            if refit(models): last_n, last_models = n, models; final_done = not run
        except Exception as e: print("fit failed:", repr(e)[:200], flush=True)
    if "--once" in sys.argv or (not run and final_done): break
    time.sleep(POLL)
