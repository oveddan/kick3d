"""Pulisic's labels from the yellow ball's colour (experiments/ball/ball_track/detect.py, experiments/ball/ball_track/detections.json), all views but the front one. No network. -> work/pulisic.json
    pipeline/workflow/.venv/bin/python -B training/ball_detector/pulisic.py"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; W = HERE / "work"; sys.path[:0] = [str(HERE), str(ROOT / "experiments/ball/ball_track"), str(ROOT / "pipeline"), str(ROOT / "experiments/first_kick/sequence")]
import cv2, numpy as np, sheet, pick     # noqa: E402
from detect import score_map     # noqa: E402
from common import CONTACT, Video, load_cams     # noqa: E402
load = lambda p: json.loads((ROOT / p).read_text()); 
VIDEO = "video/pulisic-bicycle-kick.mp4"; STEP = {"live": 2, "side": 2, "low": 2, "goal": 4}


def box(im, c, half):
    x0, y0 = max(0, int(c[0] - half)), max(0, int(c[1] - half)); s = score_map(im[y0:int(c[1] + half) + 1, x0:int(c[0] + half) + 1]); s = cv2.GaussianBlur(s, (3, 3), 0)
    if s.max() < .12: return None
    n, lab, st, mid = cv2.connectedComponentsWithStats((s > .3 * s.max()).astype(np.uint8)); k = min(range(1, n), key=lambda k: np.hypot(*(mid[k] + [x0, y0] - c)) - (5 if st[k][4] > 40 else 0)); a, b, w, h, _ = st[k]
    if np.hypot(*(mid[k] + [x0, y0] - c)) > 8 or a <= 0 or b <= 0 or a + w >= s.shape[1] or b + h >= s.shape[0]: return None
    return [float(x0 + a - .5), float(y0 + b - .5), float(x0 + a + w + .5), float(y0 + b + h + .5)]


def main():
    held = {f["frame"] for f in load("handmarks/frames.json")["frames"]} | {p["frame"] for p in pick.P if p["video"] == VIDEO and p["split"] == "test"}; det = load("experiments/ball/ball_track/detections.json")["det"]; tm = load("experiments/ball/ball_track/time_maps.json"); V = Video(); out = []; cams = load_cams(); B = load('experiments/ball/ball_track/ball.json')['frames']; C = load('experiments/ball/ball_track/cameras.json')['views']; T = np.array([f['offset'] for f in B]); X = np.array([f['xyz'] for f in B])
    sam = [r for r in load("experiments/ball/ball_model/results_sam3.json")["test1_frames"] if r["view"] != "front"]
    still = {v: sorted((r["offset"], d["x"], d["y"]) for r in sam if r["view"] == v for d in r["balls"] if d["conf"] > .6 and np.hypot(d["x"] - s0[0], d["y"] - s0[1]) < 90) for v, s0 in (("live", (965, 405)), ("side", (702, 291)))}
    for v, step in STEP.items():
        ks = [k for k in sorted(map(int, det[v])) if str(k) in tm[v] and -100 <= k <= 60 and not any(abs(CONTACT[v] + k - h) <= 2 for h in held)]; near, far = [k for k in ks if -24 <= k <= 30], [k for k in ks if not -24 <= k <= 30]
        for k in near[::step] + far[::4 * step]:
            c = np.array(det[v][str(k)]); im = V.view(v, k)
            if not (8 < c[0] < 1912 and 8 < c[1] < 1072): continue
            b = box(im, c, 90 if v in ("low", "goal") else 32)
            if b is None or k not in cams[v]: continue
            # the colour leaves out the ball's red patches: at least the size of the known 3D ball there, round the known place
            P = np.array([np.interp(C[v][str(k)]["real_offset"], T, X[:, j]) for j in range(3)]); q = cams[v][k].project(P)[0]; d = 0.22 * cams[v][k].focal / float(cams[v][k].depth(np.atleast_2d(P))[0])
            if np.hypot(*(q - c)) > max(6, .6 * d): continue
            b = [float(min(b[0], q[0] - .53 * d)), float(min(b[1], q[1] - .53 * d)), float(max(b[2], q[0] + .53 * d)), float(max(b[3], q[1] + .53 * d))]
            more = []
            if v in still:                                 # the still ball by the boards: SAM 3 found it in every other picture of ball_model's test
                if not still[v][0][0] <= k <= still[v][-1][0]: continue
                q = box(im, np.array([np.interp(k, [s[0] for s in still[v]], [s[j] for s in still[v]]) for j in (1, 2)]), 16)
                if q is None: continue
                more = [(q, "spare")]
            i = "pulisic_%s_%05d" % (v, CONTACT[v] + k); cv2.imwrite(str(W / "frames" / (i + ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 93]); out.append(dict(id=i, clip="pulisic", shot="pulisic_" + v, video=VIDEO, frame=CONTACT[v] + k, t=round(k / 60, 4), contact=CONTACT[v], boxes=[(b, "match")] + more))
    (W / "pulisic.json").write_text(json.dumps(out)); return out, sam


if __name__ == "__main__":
    import collections
    out, sam = main(); print(len(out), collections.Counter(r["shot"] for r in out)); T = []
    for r in out: b = r["boxes"][0][0]; s = max(70, 4 * max(b[2] - b[0], b[3] - b[1])); T.append((r["id"], [(b[0] + b[2] - s) / 2, (b[1] + b[3] - s) / 2, s], [(b, (0, 255, 0), "%d" % (b[3] - b[1]))]))
    for r in out:
        for b, k in r["boxes"][1:]: T.append((r["id"], [b[0] - 28, b[1] - 28, 70], [(b, (255, 0, 255), k)]))
    sheet.tiles(T, "pulisic.jpg", 14, 140)
