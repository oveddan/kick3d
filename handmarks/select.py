"""Choose the 36 pictures to be marked by hand, and cut their crops.

    uv run -q python handmarks/select.py            first run: choose, freeze frames.json, cut pictures
                                                    later runs: check the frozen list, rebuild the pictures only
    uv run -q python handmarks/select.py --check    check only, write nothing

The choice uses the angle, the time and a fixed seed. It never reads an error, a label verdict, the exclusion list or the
fitted joints. The fitted body is read afterwards, only to write the stage-2 proposals (proposals.json), without the feet.
"""
import sys
sys.path[:] = [p for p in sys.path if not p.rstrip("/").endswith("handmarks")]   # this file is called select.py: do not hide Python's own "select"
import argparse, hashlib, json, random
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "baseline/sam3d"))
import common as C  # noqa: E402

SEED = 20261222
VIEWS = ("live", "side", "front")
# offsets from contact, in video frames (60 a second); the pictures are 2 frames apart. Read off the pictures by eye.
PHASES = {"approach": (-30, -18, 3), "take-off": (-16, -8, 2), "inverted/contact": (-6, 12, 4), "landing": (14, 30, 3)}   # first, last, how many per angle
MIN_GAP = 4                     # frames between two chosen pictures of one angle, so neighbours are never both taken
MARGIN, MIN_SIDE = 2.0, 256     # crop side = this many times the longer side of his box, at least this many pixels
VIDEO = "video/pulisic-bicycle-kick.mp4"
PROPOSED = ["head"] + [f"{s}_{j}" for j in ("shoulder", "elbow", "wrist", "hip", "knee") for s in ("right", "left")]


def digest(frames): return hashlib.sha256(json.dumps(frames, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def choose(offsets):
    """{view: [(offset, phase)]}: random inside each phase, redrawn until no two of one angle are closer than MIN_GAP."""
    rng = random.Random(SEED); out = {}
    for v in VIEWS:
        while True:
            got = sorted((o, p) for p, (a, b, n) in PHASES.items() for o in rng.sample([o for o in offsets if a <= o <= b], n))
            if all(b[0] - a[0] >= MIN_GAP for a, b in zip(got, got[1:])): break
        out[v] = got
    return out


def player_box(e):
    """His outline (SAM 3) joined with the box the crops were made from, in frame pixel edges."""
    x0, y0, x1, y1 = e["person_box"]; m = cv2.imread(str(ROOT / "baseline/sam3d/out_kick/crops" / f"{e['id']}_mask.png"), 0)
    ys, xs = np.nonzero(m > 127); z = e.get("zoom", 1.0) or 1.0; cx, cy = e["crop"][:2]
    return [int(np.floor(min(x0, cx + xs.min() / z))), int(np.floor(min(y0, cy + ys.min() / z))),
            int(np.ceil(max(x1, cx + (xs.max() + 1) / z))), int(np.ceil(max(y1, cy + (ys.max() + 1) / z)))]


def crop_of(box):
    side = int(np.ceil(max(MIN_SIDE, MARGIN * max(box[2] - box[0], box[3] - box[1]))))
    x = int(np.clip((box[0] + box[2]) // 2 - side // 2, 0, 1920 - side)); y = int(np.clip((box[1] + box[3]) // 2 - side // 2, 0, 1080 - side))
    return [x, y, x + side, y + side]


def build():
    E = {(e["view"], e["offset"]): e for e in json.loads((ROOT / "baseline/sam3d/out_kick/index.json").read_text())["entries"]}
    frames = []
    for v, got in choose(sorted({o for _, o in E})).items():
        for o, p in got:
            e = E[v, o]; box = player_box(e)
            frames.append(dict(id=e["id"], view=v, offset=o, phase=p, frame=e["frame"], box=box, crop=crop_of(box)))
    return frames


def proposals(frames):
    """The fitted body drawn into each picture. No feet, by design: they are not even written to the file."""
    raw = (ROOT / "baseline/sam3d/fit_kick/body.json").read_bytes(); body = json.loads(raw)["moments"]; cams = C.load_views(); out = {}
    for f in frames:
        J = body[str(f["offset"])]["joints"]; cam = cams[f["view"]][str(f["offset"])]["camera"]
        out[f["id"]] = {n: [round(float(c), 2) for c in C.project(cam, J[n])] for n in PROPOSED}
        x0, y0, x1, y1 = f["crop"]
        assert all(x0 <= x < x1 and y0 <= y < y1 for x, y in out[f["id"]].values()), f"{f['id']}: a proposal is outside the crop"
    return dict(source="baseline/sam3d/fit_kick/body.json", source_sha256=hashlib.sha256(raw).hexdigest(), pictures=out)


def pictures(frames):
    cap = cv2.VideoCapture(str(ROOT / VIDEO)); (HERE / "crops").mkdir(exist_ok=True); (HERE / "thumbs").mkdir(exist_ok=True)
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f["frame"]); ok, im = cap.read(); assert ok and im.shape[:2] == (1080, 1920), f
        x0, y0, x1, y1 = f["crop"]; cv2.imwrite(str(HERE / "crops" / f"{f['id']}.png"), im[y0:y1, x0:x1])
        t = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA); b = [round(c / 2) for c in f["box"]]
        cv2.rectangle(t, (b[0] - 6, b[1] - 6), (b[2] + 6, b[3] + 6), (0, 230, 255), 3)
        cv2.imwrite(str(HERE / "thumbs" / f"{f['id']}.jpg"), t, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    frames = build(); h = digest(frames); dest = HERE / "frames.json"
    if dest.exists():
        old = json.loads(dest.read_text())
        if digest(old["frames"]) != old["sha256"]: sys.exit("frames.json was edited: its list does not match its hash")
        if old["sha256"] != h: sys.exit("frames.json is frozen and this script would now choose differently; nothing written")
        print("frozen list confirmed", h)
    elif a.check: sys.exit("no frames.json yet")
    if a.check: return
    pictures(frames)
    if not dest.exists():
        dest.write_text(json.dumps(dict(note="FROZEN test set, chosen by handmarks/select.py. Do not edit.", video=VIDEO, seed=SEED, min_gap_frames=MIN_GAP,
                                        phases={k: dict(first=v[0], last=v[1], per_angle=v[2]) for k, v in PHASES.items()}, sha256=h, frames=frames), indent=1))
    pj = HERE / "proposals.json"; new = proposals(frames)
    if not pj.exists(): pj.write_text(json.dumps(new, indent=1))
    elif json.loads(pj.read_text()) != new: sys.exit("proposals.json is frozen and the fitted body has changed since; proposals left as they were")
    print(len(frames), h); print(Counter((f["view"], f["phase"]) for f in frames))
    for v in VIEWS: print(v, [f["offset"] for f in frames if f["view"] == v])


if __name__ == "__main__": main()
