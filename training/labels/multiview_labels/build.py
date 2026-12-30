"""Extra training pictures labelled from the chain's stored 3D runs. Places from ViTPose, left and right from the 3D. Local only, nothing is uploaded.
    pipeline/workflow/.venv/bin/python -B training/labels/multiview_labels/build.py         (needs the ViTPose service on 8782; its answers are kept in work/)
-> work/data/train/ (pictures and _annotations.coco.json, in run C's 17 joints), manifest.json, work/sheet_*.jpg to look at. Rules: settings.json, by_eye.json."""
import collections, hashlib, json, random, sys
from pathlib import Path
import cv2
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "pipeline/live"), str(ROOT / "pipeline/live/cam")]
import body3d
from joints import NAMES, look_vitpose
from sequence import around
J = lambda p: json.loads(Path(p).read_text())
S, W, DATA = J(HERE / "settings.json"), HERE / "work", HERE / "work/data/train"
EYE = J(HERE / "by_eye.json") if (HERE / "by_eye.json").exists() else {"refused": {}}
COPY = {k: v for k, v in EYE.get("copies", {}).items() if k != "note"}         # shot that replays another shot's frames: offset
RUN = {"seriea": "seriea", "yfb": "bellingham", "rnvd": "debruyne", "pulisic": "pulisic", "ronaldo": "ronaldo"}         # never yamal; pfof has no 3D
PAIRS = {"hips": [(11, 12)], "legs": [(13, 14), (15, 16)], "arms": [(5, 6), (7, 8), (9, 10)]}
shots, P = J(ROOT / "training/labels/shots.json"), J(ROOT / "training/labels/pictures.json")["pictures"]
VIDEO = {c: v["video"] for c, v in shots["clips"].items()}
sha = lambda b: hashlib.sha256(b).hexdigest()


def held():
    """{(clip, frame): why}: nothing within 2 frames of these is written"""
    H = {}
    for f in J(ROOT / "handmarks/frames.json")["frames"]:
        H.setdefault(("pulisic", f["frame"]), "hand-marked scoring picture")
    by = {p["id"]: p for p in P}
    for f in (ROOT / "training/labels/corrections").glob("*.json"):
        H.setdefault((by[f.stem]["clip"], by[f.stem]["frame"]), "a picture he answered")
        if by[f.stem]["shot"] in COPY:
            H.setdefault((by[f.stem]["clip"], by[f.stem]["frame"] - COPY[by[f.stem]["shot"]]), "a copy of a picture he answered")
    for p in P:
        if p["split"] == "test":
            H.setdefault((p["clip"], p["frame"]), "test picture")
    for i in J(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]:
        H.setdefault(("pulisic", i["video_frame"]), "Pulisic front picture")
    for f in [*J(ROOT / "training/pose_finetunes/v1/manifest.json")["ronaldo_test_frames_held_out"], *J(ROOT / "training/dataset/ronaldo_test/marks_frame.json")["frames"]]:
        H.setdefault(("ronaldo", int(f)), "Ronaldo test frame")
    return H


def longest(seq, X, pairs):
    """the longest stretch of instants in which no joint of these pairs is lost and no pair lies in one place -> (kept, broken)"""
    seen, n = np.array(seq["joint_views"]), len(X)
    broken = np.zeros(n, bool)
    for l, r in pairs:
        broken |= np.isnan(X[:, [l, r], 0]).any(1) | (seen[:, [l, r]] == 0).any(1) | (np.linalg.norm(X[:, l] - X[:, r], axis=1) < S["touch_m"])
    zero, runs, a = int(np.argmin(np.abs(seq["times"]))), [], None
    for i in range(n + 1):
        if i < n and not broken[i]:
            a = i if a is None else a
        elif a is not None:
            runs.append((a, i))
            a = None
    keep = np.zeros(n, bool)
    if runs:
        a, b = max(runs, key=lambda r: (r[1] - r[0], -min(abs(k - zero) for k in range(*r))))
        keep[a:b] = b - a >= S["least_instants"]
    return keep, broken


def lean(q):
    d = (q[5] + q[6]) / 2 - (q[11] + q[12]) / 2
    return float(np.degrees(np.arctan2(d[0], -d[1])))


def plan():
    """every (view, frame) that passed the bar, with its 3D in the picture, and what became of it"""
    H, rows, windows = held(), [], {}
    train = {(p["clip"], p["frame"] - k) for p in P for k in (0, COPY.get(p["shot"], 0))}
    for c, d in RUN.items():
        E = [json.loads(x) for x in (ROOT / "pipeline/live/out/cam-diagnosis/body-after" / d / "events.jsonl").read_text().splitlines()]
        s = [e for e in E if e["step"] == "body3d_seq"][-1]
        X = np.array([[[np.nan] * 3 if p is None else p for p in q] for q in s["joints"]], float)
        assert s["verdict"] in ("good", "rough") and s["checks"]["left is left"]["ok"] is not False
        legs, bl = longest(s, X, [(13, 14), (15, 16)])
        arms, ba = longest(s, X, [(7, 8), (9, 10)])
        windows[c] = dict(times=[s["times"][0], s["times"][-1]], instants=len(X), legs_broken=np.flatnonzero(bl).tolist(), legs_kept=[int(v) for v in np.flatnonzero(legs)[[0, -1]]] if legs.any() else None,
                          arms_broken=np.flatnonzero(ba).tolist(), arms_kept=[int(v) for v in np.flatnonzero(arms)[[0, -1]]] if arms.any() else None)
        for v in s["views"]:
            if not v.get("used"):
                continue
            at = {}
            for n, f in enumerate(v["frames"]):
                if f is not None:
                    at.setdefault(f, []).append((abs(v["contact"] + s["times"][n] * s["fps"] / v["speed"] + v["shift"] - f), n))
            for f, w in sorted(at.items()):
                n = min(w)[1]
                g = v["cameras"][n]
                cam = body3d.View(dict(shot=0, people=[], camera=dict(position=g[:3], rotation=np.reshape(g[3:12], (3, 3)), focal=g[12], k1=g[13])))
                cam.scale(np.nanmean(X[n, 5:], 0))
                shot = next(q["id"] for q in shots["shots"] if q["clip"] == c and q["range"][0] <= f <= q["range"][1])
                near = [H[c, f + k] for k in (0, -1, 1, -2, 2) if (c, f + k) in H]
                why = ("fails the bar" if v["miss_pct"] > 4 or s["n_views"][n] < 3 or (~np.isnan(X[n, 5:, 0])).sum() < 10 else "a test view" if shot in S["never"]["shots"]
                       else "within 2 frames of: " + near[0] if near else "already a training picture" if (c, f) in train else "legs lost or crossing" if not legs[n] else None)
                rows.append(dict(id="mv_%s_v%s_%05d" % (c, v["shot"], f), clip=c, view=v["shot"], shot=shot, frame=f, instant=n, time=s["times"][n], arms_ok=bool(arms[n]), why=why, q=cam.px(X[n]), tall=1.8 * cam.ppm))
    return rows, windows


def ask(rows):
    """ViTPose on every frame needed, and the frame itself -> {id: people}, {id: picture}"""
    path = W / "vitpose.json"
    old, ims = J(path) if path.exists() else {}, {}
    for c in RUN:
        want = {r["frame"]: r for r in rows if r["clip"] == c}
        cap = cv2.VideoCapture(str(ROOT / VIDEO[c]))
        for f in range(max(want, default=-1) + 1):
            assert cap.grab()
            if f in want:
                r, im = want[f], cap.retrieve()[1]
                assert im.shape[:2] == (1080, 1920)
                ims[r["id"]] = im
                if r["id"] not in old:
                    q = r["q"][~np.isnan(r["q"][:, 0])]
                    old[r["id"]] = [dict(xy=np.round(p["xy"], 2).tolist(), conf=np.round(p["conf"], 3).tolist(), score=p["score"], turn=p["turn"]) for p in look_vitpose(im, [float(x) for x in around(q, np.ones(len(q)))])["people"]]
    path.write_text(json.dumps(old))
    return old, ims


def name(xy, q):
    """2D joints with the names the 3D gives them -> (order to read them in, the groups exchanged, the groups with little between the two)"""
    k, turned, close = np.arange(17), [], []
    for g, pairs in PAIRS.items():
        a = b = m = 0
        for l, r in pairs:
            if not np.isnan(q[[l, r]]).any():
                m += 1
                a += np.linalg.norm(xy[l] - q[l]) + np.linalg.norm(xy[r] - q[r])
                b += np.linalg.norm(xy[r] - q[l]) + np.linalg.norm(xy[l] - q[r])
        if b < a:
            turned.append(g)
            for l, r in pairs:
                k[[l, r]] = r, l
        close.append((g, abs(a - b) / max(m, 1)))
    return k, turned, close


def cut_out(im, b):         # training/labels/select.py
    x0, y0, x1, y1 = b
    m = 0.35 * max(x1 - x0, y1 - y0) + 6
    a, t, d, e = int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(im.shape[1], x1 + m)), int(min(im.shape[0], y1 + m))
    cut = im[t:e, a:d]
    k = min(1.0, 640 / max(cut.shape[:2]))
    return [a, t, d, e], cv2.resize(cut, (round(cut.shape[1] * k), round(cut.shape[0] * k)), interpolation=cv2.INTER_AREA) if k < 1 else cut


def label(r, people):
    """fills r with its joints, or r["why"]"""
    q, tall = r["q"], r["tall"]
    ok = ~np.isnan(q[:, 0])
    def off(p):
        k = name(np.array(p["xy"]), q)[0]
        return np.median(np.linalg.norm(np.array(p["xy"])[k][ok][5:] - q[ok][5:], axis=1)) / tall
    p = min(people, key=off)
    if p["score"] < 0.35:
        r["why"] = "ViTPose unsure of him"
        return
    xy, conf = np.array(p["xy"]), np.array(p["conf"])
    k, r["exchanged"], close = name(xy, q)
    r["little_between"] = [g for g, d in close if 100 * d / tall < 4]
    good = conf > 0.3
    if good.sum() < 7:
        r["why"] = "ViTPose unsure of him"
        return
    lo, hi = xy[good].min(0), xy[good].max(0)
    r["box"] = [*(lo - 0.08 * max(hi - lo)), *(hi + 0.08 * max(hi - lo))]
    xy, r["conf"], r["off"], r["no"] = xy[k], conf[k], 100 * np.linalg.norm(xy[k] - q, axis=1) / tall, {}
    for j, n in enumerate(NAMES):
        r["no"][n] = ("eye or ear" if 1 <= j <= 4 else "lost in 3D" if not ok[j] else "arms lost or crossing" if 7 <= j <= 10 and not r["arms_ok"] else "far from the 3D" if r["off"][j] > S["far_pct"]
                      else "outside the picture" if not (0 <= xy[j, 0] < 1920 and 0 <= xy[j, 1] < 1080) else EYE.get("joints", {}).get(r["id"], {}).get(n))
    r["xy"], r["lean"], r["turn"] = xy, lean(xy), p["turn"]
    if sum(r["no"][n] is None for n in NAMES[5:]) < S["least_joints"]:
        r["why"] = "fewer than 8 body joints labelled"


def main():
    W.mkdir(exist_ok=True)
    rows, windows = plan()
    todo = [r for r in rows if not r["why"]]
    people, ims = ask(todo)
    for r in todo:
        label(r, people[r["id"]])
        if not r["why"]:
            for key, why in EYE["refused"].items():             # "clip view first last"
                c, v, a, b = key.split()
                if r["clip"] == c and str(r["view"]) == v and int(a) <= r["frame"] <= int(b):
                    r["why"] = "by eye: " + why
    out = [r for r in rows if not r["why"]]
    # none of these may be here
    H, ans = held(), {f.stem for f in (ROOT / "training/labels/corrections").glob("*.json")}
    marks, his = {f["frame"] for f in J(ROOT / "handmarks/frames.json")["frames"]}, {(p["clip"], p["frame"] - k) for p in P if p["id"] in ans for k in (0, COPY.get(p["shot"], 0))}
    for r in out:
        c, near = r["clip"], range(r["frame"] - 2, r["frame"] + 3)
        assert c not in ("yamal", "pfof") and VIDEO[c] != VIDEO["yamal"] and r["shot"] not in ("pulisic_front", "ronaldo_side_slow")
        assert not (c == "pulisic" and marks & set(near)) and not his & {(c, f) for f in near} and not {(c, f) for f in near} & set(H)
        assert (c, r["frame"]) not in {(p["clip"], p["frame"] - k) for p in P for k in (0, COPY.get(p["shot"], 0))}
    assert len({(r["clip"], r["frame"]) for r in out}) == len(out)
    # the same by picture, not by number: each held-out crop is looked for in every written frame of its video (as training/pose_finetunes/v5/build.py)
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(float)
    refs = [("pulisic", f["id"], ROOT / "handmarks/crops" / (f["id"] + ".png"), f["crop"]) for f in J(ROOT / "handmarks/frames.json")["frames"]]
    refs += [("pulisic", i["file_name"], ROOT / "training/pose_finetunes/v1/work/data/front" / i["file_name"], i["crop_box"]) for i in J(ROOT / "training/pose_finetunes/v1/work/data/front/_annotations.coco.json")["images"]]
    refs += [("ronaldo", i["file_name"], ROOT / "training/dataset/ronaldo_test/test" / i["file_name"], i["crop_box"]) for i in J(ROOT / "training/dataset/ronaldo_test/test/_annotations.coco.json")["images"]]
    refs += [(p["clip"], p["id"], ROOT / "training/labels/crops" / (p["id"] + ".png"), p["crop"]) for p in P if p["split"] == "test" and p["clip"] in RUN or p["id"] in ans and p["clip"] in RUN]
    alike = []
    for c, n, f, b in refs:
        s, b = small(cv2.imread(str(f))), [int(round(v)) for v in b]
        for r in out:
            if r["clip"] == c:
                cut = ims[r["id"]][max(b[1], 0):b[3], max(b[0], 0):b[2]]
                alike.append((round(float(np.abs(small(cut) - s).mean()), 2), r["id"], n))
    alike.sort()
    assert alike[0][0] >= 2.0, alike[:5]
    # write
    DATA.mkdir(parents=True, exist_ok=True)
    for f in DATA.glob("*"):
        f.unlink()
    images, notes = [], []
    for r in out:
        r["crop"], pic = cut_out(ims[r["id"]], r["box"])
        k = pic.shape[1] / (r["crop"][2] - r["crop"][0])
        at = lambda v: ((v[0] - r["crop"][0] + 0.5) * k, (v[1] - r["crop"][1] + 0.5) * k)
        h, w = pic.shape[:2]
        kp = []
        for j, n in enumerate(NAMES):
            kp += [0, 0, 0] if r["no"][n] else [round(float(v), 2) for v in at(r["xy"][j])] + [2]
        (x0, y0), (x1, y1) = at(r["box"][:2]), at(r["box"][2:])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        cv2.imwrite(str(DATA / (r["id"] + ".jpg")), pic, [cv2.IMWRITE_JPEG_QUALITY, 98])
        i = len(images)
        images.append(dict(id=i, file_name=r["id"] + ".jpg", width=w, height=h, extra=dict(clip=r["clip"], view=r["view"], shot=r["shot"], frame=r["frame"], instant=r["instant"], time=r["time"], lean=round(r["lean"], 1),
                           looked_at=False, source="multiview", names_exchanged_against_vitpose=r["exchanged"], little_between=r["little_between"])))
        notes.append(dict(id=i, image_id=i, category_id=1, bbox=[round(float(v), 2) for v in (x0, y0, x1 - x0, y1 - y0)], area=round(float((x1 - x0) * (y1 - y0)), 1), iscrowd=0, keypoints=kp, num_keypoints=sum(v > 0 for v in kp[2::3])))
    C = J(ROOT / "training/pose_finetunes/v7/work/data/train/_annotations.coco.json")
    assert C["categories"][0]["keypoints"] == NAMES
    text = json.dumps(dict(images=images, annotations=notes, categories=C["categories"]), indent=1)
    (DATA / "_annotations.coco.json").write_text(text)
    count = {}
    for c in RUN:
        L, R = [r for r in out if r["clip"] == c], [r for r in rows if r["clip"] == c]
        no = collections.Counter(r["no"][n] for r in L for n in NAMES)
        count[c] = dict(with_3d=len(R), written=len(L), views=dict(collections.Counter(str(r["view"]) for r in L)), over_40=sum(abs(r["lean"]) > 40 for r in L), head_below_hips=sum(abs(r["lean"]) > 90 for r in L), labelled=no.pop(None, 0), not_labelled=dict(no),
                        far_by_joint=dict(collections.Counter(n for r in L for n in NAMES if r["no"][n] == "far from the 3D")), exchanged={g: sum(g in r["exchanged"] for r in L) for g in PAIRS}, little_between={g: sum(g in r["little_between"] for r in L) for g in PAIRS}, left_out=dict(collections.Counter(r["why"] for r in R if r["why"])))
    keep = lambda r: {k: r[k] for k in ("id", "clip", "view", "shot", "frame", "instant", "time", "why")}
    (HERE / "manifest.json").write_text(json.dumps(dict(note="Made by build.py. The pictures are in work/, not in git.", settings_sha256=sha((HERE / "settings.json").read_bytes()), annotations_sha256=sha(text.encode()), total=len(out), clips=count, windows=windows, by_eye=EYE,
        held_out_check=dict(frames_held=len(H), within_2_frames=0, closest_by_picture=alike[:5], limit=2.0), left_out=[keep(r) for r in rows if r["why"] and not r["why"].startswith("fails")], files=[r["id"] + ".jpg" for r in out]), indent=1, default=lambda o: o.item()) + "\n")
    for c, n in count.items():
        print(c, json.dumps(n), "\n  ", windows[c])
    print("total", len(out), "closest held-out by picture", alike[:3])
    sheets(out, ims)
    return rows, out, ims


def tile(r, im, size=300):
    x0, y0, x1, y1 = r["box"]
    h = 0.62 * max(x1 - x0, y1 - y0)
    k, c = size / 2 / h, np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    t = cv2.warpAffine(im, np.float32([[k, 0, size / 2 - k * c[0]], [0, k, size / 2 - k * c[1]]]), (size, size), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    p = lambda j: tuple(int(v) for v in (r["xy"][j] - c) * k + size / 2)
    for a, b in [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (5, 11), (6, 12), (5, 6), (11, 12)]:
        if not r["no"][NAMES[a]] and not r["no"][NAMES[b]]:
            cv2.line(t, p(a), p(b), (200, 200, 200) if (b - a) % 2 else (255, 90, 0) if a % 2 else (0, 140, 255), 2, cv2.LINE_AA)
    for j, n in enumerate(NAMES):
        if not r["no"][n]:
            cv2.circle(t, p(j), 3, (255, 255, 255) if j == 0 else (255, 90, 0) if j % 2 else (0, 140, 255), -1, cv2.LINE_AA)
    cv2.putText(t, "%s v%s %d %+d" % (r["clip"], r["view"], r["frame"], r["lean"]), (4, 14), 0, .45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(t, "%s v%s %d %+d" % (r["clip"], r["view"], r["frame"], r["lean"]), (4, 14), 0, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def sheets(out, ims):
    for f in W.glob("sheet_*.jpg"):
        f.unlink()
    a = [r for r in out if abs(r["lean"]) > 40]
    b = [r for r in out if abs(r["lean"]) <= 40]
    b = sorted(random.Random(20261224).sample(b, min(40, len(b))), key=lambda r: r["id"])
    for kind, L in (("leaning", a), ("others", b)):
        for k in range(0, len(L), 24):
            t = [tile(r, ims[r["id"]]) for r in L[k:k + 24]]
            t += [np.zeros_like(t[0])] * (-len(t) % 6)
            cv2.imwrite(str(W / ("sheet_%s_%d.jpg" % (kind, k // 24 + 1))), np.vstack([np.hstack(t[i:i + 6]) for i in range(0, len(t), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
