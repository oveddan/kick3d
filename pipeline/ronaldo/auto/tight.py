"""Phase A for the sixth view, the tight follow shot (frames 1724-1748). Same scripts as the other five shots, own folder: pipeline/ronaldo/auto/tight/.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    uv run -q --with numpy --with opencv-python-headless python pipeline/ronaldo/auto/tight.py plan | seg [--dry-run] | track | body [--dry-run]

plan.json, seg/, crops/, raw/, index.json, cost.log live in tight/, so the five-shot files are not touched. Cameras: pipeline/ronaldo/cam2/cameras_v2.json.
Seed: one point on him placed by eye by a model at frame 1745, where nobody stands in front of him (at contact he is mostly above the picture).
Keys come only from the session key helper: reading one with `op` is switched off here. Caps over all runs: 40 Roboflow calls, $0.60 on fal.
"""
import json
import sys

import cv2

import lib as L

ROOT = L.HERE / "tight"; FIRST, LAST, CONTACT, RATE, SIDE = 1724, 1748, 1736, 1.0, 1080
SEED = (1745, (1340.0, 640.0))


def patch():
    """Point the phase A scripts at this one shot."""
    views = L.load(L.ROOT / "ronaldo/cam2/cameras_v2.json")["views"]; cams = {"tight": {int(e["frame"]): e for e in views["tight"]["frames"].values()}}
    L.SHOTS = ["tight"]; L.cameras = lambda *_: cams; L.marks = lambda: {"tight": (SEED[0], L.np.array(SEED[1]))}
    return cams["tight"]


def plan(cams):
    ROOT.mkdir(exist_ok=True); out, tiles, vid = [], [], L.Video()
    for f in range(FIRST, LAST + 1):
        e = cams[f]; p = L.carry(cams[SEED[0]]["camera"], e["camera"], SEED[1])[0]; box = L.square(*p, SIDE)
        out.append({"id": f"tight_{f}", "shot": "tight", "frame": f, "offset": f - CONTACT, "t": round((f - CONTACT) * RATE / 25, 4), "camera_verdict": e["verdict"], "region": box})
        im = cv2.resize(vid.get(f)[box[1]:box[3], box[0]:box[2]], (240, 240), interpolation=cv2.INTER_AREA); L.label(im, f"{f} {out[-1]['t']:+.2f}s {e['verdict']}")
        if f == SEED[0]: cv2.circle(im, tuple(int((a - b) * 240 / SIDE) for a, b in zip(SEED[1], box)), 5, (0, 0, 255), 2)
        tiles.append(im)
    L.sheet(tiles, ROOT / "plan_tight.jpg", 9)
    shot = {"contact_frame": CONTACT, "contact_note": "+-1 frame, from ronaldo/cam2/contact_tight.py; not from the ball", "rate": RATE, "seed_frame": SEED[0], "seed_px": SEED[1], "seed_by": "placed by eye by a model", "region_side": SIDE, "n": len(out), "first": FIRST, "last": LAST}
    (ROOT / "plan.json").write_text(json.dumps({"note": "tight shot, see tight.py", "video": str(L.VIDEO.relative_to(L.ROOT.parent)), "shots": {"tight": shot}, "frames": out}, indent=1)); print(len(out), "pictures planned")
    return 0


def helper_only(mod):
    """No fallback: stop unless the key helper answers for this service, and never run `op`."""
    def refuse(*_): raise SystemExit("the key helper did not answer; `op` is switched off in tight.py")
    mod.read_key = refuse; mod.OP = "/nonexistent/op"
    if mod.helper() is None: refuse()


def main():
    what, rest = sys.argv[1], sys.argv[2:]; cams = patch()
    if what == "plan": return plan(cams)
    if what == "track":
        import track; return track.main(["--root", str(ROOT)])
    if what == "seg":
        import seg_all as A; helper_only(A.S); return A.main(["--root", str(ROOT), "--max-calls", "40", *rest])
    if what == "body":
        import run_body as B; helper_only(B.R); return B.main(["--root", str(ROOT), "--cap", "0.60", *rest])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
