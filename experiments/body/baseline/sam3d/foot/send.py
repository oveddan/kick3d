"""Send variants B-F (90 pictures) to SAM 3D Body through the session key helper ONLY. One ledger (foot/cost.log), hard cap $2.00.

  KICK3D_KEYHELPER=http://127.0.0.1:8799 uv run -q --with numpy --with opencv-python-headless --with scipy python experiments/body/baseline/sam3d/foot/send.py [--dry-run] [--only B/live_-006]

Uses run_sam3d.Fal. The 1Password fallback is disabled here: read_key() raises. Resumable; a picture with ok=true is not re-sent."""
import json, sys, threading, time
import cv2
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import run_sam3d as R  # noqa: E402
CAP, EST = 2.00, R.EST_PER_CALL


def no_op(): raise SystemExit("key helper not answering: refusing to fall back to 1Password")


R.read_key = no_op
LOCK, STOP = threading.Lock(), threading.Event()


def check_mask(v, e, mask):
    """B-E must go out with the mask prep.py last made for them, F with none; anything else would silently be another variant."""
    if v == "F":
        if mask.exists(): raise SystemExit(f"{v}/{e['id']}: F must have no mask, found {mask}")
        return
    if not mask.exists(): raise SystemExit(f"{v}/{e['id']}: mask missing, run prep.py")
    n = lambda p: int((cv2.imread(str(p), 0) > 127).sum()); a = n(HERE.parent / "out_kick/crops" / mask.name)
    want = json.loads((HERE / "masks.json").read_text())[e["id"]]["area_vs_A"][v]
    if abs(n(mask) / a - want) > 1e-6: raise SystemExit(f"{v}/{e['id']}: mask does not match masks.json, run prep.py")


def log(id_, cost, note):
    with open(HERE / "cost.log", "a") as f: f.write(json.dumps({"id": id_, "cost": cost, "t": round(time.time()), "note": note}) + "\n")


def one(job):
    v, e = job; d = HERE / v; crop, mask = d / "crops" / f"{e['id']}.jpg", d / "crops" / f"{e['id']}_mask.png"
    check_mask(v, e, mask); fal = R.Fal(R.BASE, "data-uri", 1.0)
    inp = {"image_url": fal.file_ref(crop, "image/jpeg"), "export_meshes": True, "include_3d_keypoints": True, "include_mhr_params": False}
    if mask.exists(): inp["mask_url"] = fal.file_ref(mask, "image/png")
    with LOCK:      # reserve in the ledger on disk before sending: a crash leaves the call counted
        if STOP.is_set(): return f"{v}/{e['id']}: not sent (stopped)"
        if R.spent(HERE) + EST > CAP + 1e-9: STOP.set(); return f"{v}/{e['id']}: not sent (cap)"
        log(f"{v}/{e['id']}", EST, "reserved")
    ok, rec, code = False, {}, 0
    try:
        ok, rec, code = fal.call(inp)
    except (Exception, SystemExit) as ex:  # noqa: BLE001  a submit may have been accepted: count it
        rec, code = {"accepted": True, "error": str(ex)[:300]}, -1; STOP.set()
    with LOCK:
        if not rec.get("accepted"): log(f"{v}/{e['id']}", -EST, "released: not accepted")
        if code in (401, 402, 403, 429): STOP.set()
    (d / "raw").mkdir(exist_ok=True)
    (d / "raw" / f"{e['id']}.json").write_text(json.dumps({"id": e["id"], "ok": bool(ok), "http": code, "mask_sent": mask.exists(), **rec}, indent=1))
    return f"{v}/{e['id']}: {'ok' if ok else 'FAILED ' + str(code) + ' ' + json.dumps(rec)[:300]}"


def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    jobs = [(v, e) for v in "BCDEF" for e in json.loads((HERE / v / "index.json").read_text())["entries"]]
    jobs = [(v, e) for v, e in jobs if not R.done(HERE / v, e["id"]) and (only is None or only == f"{v}/{e['id']}")]
    print(f"to send {len(jobs)}, about ${len(jobs) * EST:.2f}; logged ${R.spent(HERE):.2f}; cap ${CAP:.2f}; masks: {sum((HERE / v / 'crops' / (e['id'] + '_mask.png')).exists() for v, e in jobs)}; helper answers: {bool(R.helper())}")
    for v, e in jobs: check_mask(v, e, HERE / v / "crops" / f"{e['id']}_mask.png")
    if "--dry-run" in sys.argv: return
    if not R.helper(): no_op()
    with ThreadPoolExecutor(3) as ex:
        for m in ex.map(one, jobs): print(m, flush=True)
    print(f"logged ${R.spent(HERE):.2f}")


if __name__ == "__main__": main()
