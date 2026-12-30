"""How well does Roboflow's public player-and-ball detector find the ball in replay footage?

From the project root, with a key helper running:
    KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B experiments/ball/ball_model/run.py
Answers are cached in experiments/ball/ball_model/work/cache, so a second run makes no calls. Every call is logged in work/calls.jsonl (cap 700)."""
import base64, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import cv2, numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; WORK = HERE / "work"; CACHE = WORK / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
for p in (ROOT / "tools/keyhelper", ROOT / "experiments/ball/ball_track", ROOT, ROOT / "experiments/first_kick/sequence"): sys.path.append(str(p))
import client  # noqa: E402
from common import CONTACT, Video, load_cams  # noqa: E402

MODEL, VERSION = "football-players-detection-3zvbc", 20      # newest version that answered (probed from 20 down)
ASK, DEFAULT = 0.1, 0.4                                       # asked of the service; its own default, applied here
THRESH = (DEFAULT, ASK)
CAP = 700; LOG = WORK / "calls.jsonl"; LOCK = Lock()
CLIP2 = "7fq5-PfVlCg"; OFFSETS = range(-40, 41, 2); STEPS = range(-20, 21, 2); VIEWS = ("live", "side", "front")


# ------------------------------------------------------------------ calls
def calls(): return len(LOG.read_text().splitlines()) if LOG.exists() else 0


def detect(key, image, version=VERSION):
    """image: a function giving the BGR picture. Returns {predictions, image, seconds}, cached under key."""
    f = CACHE / f"{key}.json"
    if f.exists(): return json.loads(f.read_text())
    ok, jpg = cv2.imencode(".jpg", image(), [cv2.IMWRITE_JPEG_QUALITY, 95]); assert ok
    body = base64.b64encode(jpg.tobytes())
    if not client.available("roboflow"): raise SystemExit("start the key helper and set KICK3D_KEYHELPER")
    url = f"https://serverless.roboflow.com/{MODEL}/{version}?confidence={ASK}"
    for attempt in range(3):
        with LOCK:
            if calls() >= CAP: raise SystemExit("call cap reached")
            with LOG.open("a") as g: g.write(json.dumps(dict(t=time.time(), what=key)) + "\n")
        t = time.time()
        try: status, _, raw = client.request("POST", url, {"Content-Type": "application/x-www-form-urlencoded"}, body, 120)
        except client.KeyHelperError as e:
            if e.refused: raise
            status, raw = 0, str(e).encode()
        if status == 200:
            d = json.loads(raw); out = dict(predictions=d["predictions"], image=d["image"], seconds=round(time.time() - t, 3))
            f.write_text(json.dumps(out)); return out
        if 400 <= status < 500: raise SystemExit(f"refused: {status} {raw[:200]!r}")
        time.sleep(3)
    raise SystemExit(f"three failures on {key}: {status} {raw[:200]!r}")


def balls(ans, t=ASK, origin=(0, 0), zoom=1.0):
    """Ball detections in full-picture pixels, best first."""
    out = [dict(x=origin[0] + p["x"] / zoom, y=origin[1] + p["y"] / zoom, w=p["width"] / zoom, h=p["height"] / zoom, conf=round(p["confidence"], 3))
           for p in ans["predictions"] if p["class"] == "ball" and p["confidence"] >= t]
    return sorted(out, key=lambda b: -b["conf"])


def crop(im, centre):
    """640x640 around centre (kept inside the picture), upscaled 2x. -> picture, top-left corner."""
    h, w = im.shape[:2]
    x0 = int(np.clip(round(centre[0]) - 320, 0, w - 640)); y0 = int(np.clip(round(centre[1]) - 320, 0, h - 640))
    return cv2.resize(im[y0:y0 + 640, x0:x0 + 640], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), (x0, y0)


def med(a): return None if not len(a) else round(float(np.median(a)), 3)


# ------------------------------------------------------------------ test 1: Pulisic, truth known
def truth_rows():
    B = json.loads((ROOT / "experiments/ball/ball_track/ball.json").read_text()); C = json.loads((ROOT / "experiments/ball/ball_track/cameras.json").read_text())["views"]
    T = np.array([f["offset"] for f in B["frames"]]); X = np.array([f["xyz"] for f in B["frames"]])
    cams = load_cams(); rows = []
    for v in VIEWS:
        for k in OFFSETS:
            if k not in cams[v]: continue
            t = C[v][str(k)]["real_offset"]           # not k: the README's timing trap
            P = np.array([np.interp(t, T, X[:, i]) for i in range(3)]); c = cams[v][k]
            q = c.project(P)[0]; dia = 0.22 * c.focal / float(c.depth(np.atleast_2d(P))[0])
            inside = bool(np.all(np.isfinite(q)) and 0 <= q[0] < 1920 and 0 <= q[1] < 1080)
            rows.append(dict(view=v, offset=k, t=t, truth=[float(q[0]), float(q[1])], diameter_px=float(dia), in_picture=inside))
    return rows


def score(rows, field, t):
    """rows -> the numbers for one group at threshold t."""
    found = []; right = []; wrong = []; dist = []; hit15 = hit30 = any30 = false_frames = 0
    for r in rows:
        b = [d for d in r[field] if d["conf"] >= t]
        if not b: continue
        found.append(r); ds = [float(np.hypot(d["x"] - r["truth"][0], d["y"] - r["truth"][1])) for d in b]
        dist.append(ds[0]); hit15 += ds[0] <= 15; hit30 += ds[0] <= 30; any30 += min(ds) <= 30; false_frames += max(ds) > 30
        for d, e in zip(b, ds): (right if e <= 30 else wrong).append(d["conf"])
    return dict(n_frames=len(rows), frames_with_ball=len(found), best_within_15px=int(hit15), best_within_30px=int(hit30),
                any_within_30px=int(any30), median_distance_px=med(dist), detections_far=len(wrong), frames_with_a_far_detection=int(false_frames),
                median_conf_right=med(right), median_conf_wrong=med(wrong))


def test1(video):
    rows = [r for r in truth_rows() if r["in_picture"]]
    ims = {(r["view"], r["offset"]): video.view(r["view"], r["offset"]).copy() for r in rows}
    with ThreadPoolExecutor(3) as pool:
        ans = list(pool.map(lambda r: detect(f"t1_{r['view']}_{r['offset']}", lambda: ims[r["view"], r["offset"]]), rows))
    for r, a in zip(rows, ans): r["balls"] = balls(a); r["seconds"] = a["seconds"]
    return rows, ims


def groups(rows, field):
    g = {"all": rows, "within 6 of strike": [r for r in rows if abs(r["t"]) <= 6], "the rest": [r for r in rows if abs(r["t"]) > 6]}
    for v in VIEWS:
        g[v] = [r for r in rows if r["view"] == v]
        g[v + ", within 6"] = [r for r in g[v] if abs(r["t"]) <= 6]; g[v + ", rest"] = [r for r in g[v] if abs(r["t"]) > 6]
    return {str(t): {k: score(x, field, t) for k, x in g.items()} for t in THRESH}


# ------------------------------------------------------------------ test 2: white ball, no truth
def kick_shots():
    d = json.loads((ROOT / f"experiments/fresh/7fq5/truth/{CLIP2}.json").read_text())
    return [s for s in d["shots"] if s.get("shows_kick")]


def read_frames(path, wanted):
    """Read straight through (no seeking), keeping the wanted frame numbers."""
    cap = cv2.VideoCapture(str(path)); out = {}
    for n in range(max(wanted) + 1):
        if not cap.grab(): break
        if n in wanted: out[n] = cap.retrieve()[1]
    return out


def test2():
    rows = []
    for i, s in enumerate(kick_shots()):
        for k in STEPS:
            n = s["contact_frame"] + k
            if s["start"] <= n <= s["end"]:
                rows.append(dict(shot=i, angle=s["angle"], contact=s["contact_frame"], offset=k, frame=n, kicker_px=s["kicker_height_px"]))
    ims = read_frames(ROOT / f"video/{CLIP2}/source.f299.mp4", {r["frame"] for r in rows})
    with ThreadPoolExecutor(3) as pool:
        ans = list(pool.map(lambda r: detect(f"t2_{r['frame']}", lambda: ims[r["frame"]]), rows))
    for r, a in zip(rows, ans):
        r["balls"] = balls(a); r["seconds"] = a["seconds"]
        r["players"] = [[p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2]
                        for p in a["predictions"] if p["class"] in ("player", "goalkeeper") and p["confidence"] >= DEFAULT]
    return rows, ims


def box_distance(b, box):
    return float(np.hypot(max(box[0] - b["x"], 0, b["x"] - box[2]), max(box[1] - b["y"], 0, b["y"] - box[3])))


def score2(rows, t, field="balls"):
    out = []
    for i, s in enumerate(kick_shots()):
        g = sorted((r for r in rows if r["shot"] == i), key=lambda r: r["offset"])
        best = {r["offset"]: next((d for d in r[field] if d["conf"] >= t), None) for r in g}
        pairs = [(best[o], best[o + 2]) for o in best if best[o] and best.get(o + 2)]
        breaks = sum(np.hypot(a["x"] - b["x"], a["y"] - b["y"]) > 60 for a, b in pairs)
        c = next(r for r in g if r["offset"] == 0); near = None
        b0 = [d for d in c[field] if d["conf"] >= t]
        if b0 and c["players"]:
            near = min(box_distance(d, p) for d in b0 for p in c["players"])
        out.append(dict(shot=i, angle=s["angle"], contact_frame=s["contact_frame"], kicker_px=s["kicker_height_px"], n_frames=len(g),
                        frames_with_ball=sum(v is not None for v in best.values()), neighbour_pairs=len(pairs), breaks=int(breaks),
                        ball_at_contact=bool(b0), players_at_contact=len(c["players"]),
                        ball_to_nearest_player_px=None if near is None else round(near),
                        ball_near_a_player=bool(near is not None and near <= s["kicker_height_px"])))
    return out


# ------------------------------------------------------------------ test 3: crops
def test3(rows1, ims1, rows2, ims2):
    """Re-ask on a 640x640 crop (2x) where the full picture failed."""
    jobs = []
    for t in (ASK,):
        for r in rows1:        # failed at the default threshold = no ball, or best ball more than 30 px off
            b = [d for d in r["balls"] if d["conf"] >= DEFAULT]
            if not b or np.hypot(b[0]["x"] - r["truth"][0], b[0]["y"] - r["truth"][1]) > 30:
                jobs.append((r, f"t3_t1_{r['view']}_{r['offset']}", ims1[r["view"], r["offset"]], r["truth"]))
    for r in rows2:            # no truth: failed = no ball at the default threshold
        if any(d["conf"] >= DEFAULT for d in r["balls"]): continue
        near = [q for q in rows2 if q["shot"] == r["shot"] and q is not r and q["balls"]]
        if not near: r["crop"] = "no neighbour with a ball"; continue
        q = min(near, key=lambda q: (abs(q["offset"] - r["offset"]), -q["balls"][0]["conf"]))
        jobs.append((r, f"t3_t2_{r['frame']}", ims2[r["frame"]], [q["balls"][0]["x"], q["balls"][0]["y"]]))

    def one(job):
        r, key, im, centre = job
        big, origin = crop(im, centre)
        a = detect(key, lambda: big)
        r["crop_balls"] = balls(a, ASK, origin, 2.0); r["crop_centre"] = [float(centre[0]), float(centre[1])]; r["crop_seconds"] = a["seconds"]
    with ThreadPoolExecutor(3) as pool: list(pool.map(one, jobs))


def recovered(rows1, rows2):
    out = {}
    for t in THRESH:
        o = {}
        for name, sub in (("all", rows1), ("within 6 of strike", [r for r in rows1 if abs(r["t"]) <= 6]), ("the rest", [r for r in rows1 if abs(r["t"]) > 6]),
                          *[(v, [r for r in rows1 if r["view"] == v]) for v in VIEWS]):
            def right(balls_, r, t):
                b = [d for d in balls_ if d["conf"] >= t]
                return bool(b) and np.hypot(b[0]["x"] - r["truth"][0], b[0]["y"] - r["truth"][1]) <= 30
            failed = [r for r in sub if not right(r["balls"], r, t)]
            tried = [r for r in failed if "crop_balls" in r]
            o[name] = dict(n_frames=len(sub), full_picture_right=len(sub) - len(failed), failed_and_retried=len(tried),
                           recovered_by_crop=sum(right(r["crop_balls"], r, t) for r in tried),
                           right_full_or_crop=sum(right(r["balls"], r, t) or right(r.get("crop_balls", []), r, t) for r in sub))
        failed = [r for r in rows2 if not any(d["conf"] >= t for d in r["balls"])]
        tried = [r for r in failed if "crop_balls" in r]
        hits = [r for r in tried if any(d["conf"] >= t for d in r["crop_balls"])]
        o["yamal, unchecked"] = dict(n_frames=len(rows2), no_ball_full=len(failed), retried=len(tried), ball_in_crop=len(hits),
                                     ball_in_crop_within_100px_of_centre=sum(any(d["conf"] >= t and np.hypot(d["x"] - r["crop_centre"][0], d["y"] - r["crop_centre"][1]) <= 100
                                                                              for d in r["crop_balls"]) for r in hits))
        out[str(t)] = o
    return out


# ------------------------------------------------------------------ was it just this version?
OTHERS = (12,)          # 12 is the version Roboflow's own sports examples use
SIZE_MAX = 150          # px: a "ball" box bigger than this is not a ball (test 1's ball is 15-33 px)


def small(d): return max(d["w"], d["h"]) <= SIZE_MAX


def versions(rows1, ims1, rows2, ims2):
    """The same sample of frames (every 4th offset of test 1, five offsets per shot of test 2) through other versions."""
    s1 = [r for r in rows1 if r["offset"] % 8 == 0]; s2 = [r for r in rows2 if r["offset"] % 10 == 0]
    out = {}
    for v in (VERSION, *OTHERS):
        if v != VERSION:
            pre = f"v{v}_"
            with ThreadPoolExecutor(3) as pool:
                a1 = list(pool.map(lambda r: detect(f"{pre}t1_{r['view']}_{r['offset']}", lambda: ims1[r["view"], r["offset"]], v), s1))
                a2 = list(pool.map(lambda r: detect(f"{pre}t2_{r['frame']}", lambda: ims2[r["frame"]], v), s2))
            for r, a in zip(s1 + s2, a1 + a2): r[f"balls_v{v}"] = balls(a)
        field = "balls" if v == VERSION else f"balls_v{v}"
        o = {}
        for t in THRESH:
            sized = [dict(r, f=[d for d in r[field] if small(d)]) for r in s1]
            best2 = [next((d for d in r[field] if d["conf"] >= t), None) for r in s2]
            o[str(t)] = dict(pulisic=score(s1, field, t), pulisic_size_filtered=score(sized, "f", t),
                             yamal=dict(n_frames=len(s2), frames_with_ball=sum(b is not None for b in best2),
                                        best_box_bigger_than_150px=sum(b is not None and not small(b) for b in best2)))
        out[str(v)] = o
    return out


def older_full(rows1, ims1, v=12):
    """All of test 1 through version 12, plus the 2x crop on every second failed frame (to stay under the call cap)."""
    with ThreadPoolExecutor(3) as pool:
        ans = list(pool.map(lambda r: detect(f"v{v}_t1_{r['view']}_{r['offset']}", lambda: ims1[r["view"], r["offset"]], v), rows1))
    for r, a in zip(rows1, ans): r[f"balls_v{v}"] = balls(a)

    def right(b, r): b = [d for d in b if d["conf"] >= DEFAULT]; return bool(b) and np.hypot(b[0]["x"] - r["truth"][0], b[0]["y"] - r["truth"][1]) <= 30
    tried = [r for r in rows1 if not right(r[f"balls_v{v}"], r)][::3]

    def one(r):
        big, origin = crop(ims1[r["view"], r["offset"]], r["truth"])
        a = detect(f"v{v}_t3_{r['view']}_{r['offset']}", lambda: big, v)
        r[f"crop_v{v}"] = balls(a, ASK, origin, 2.0)
    with ThreadPoolExecutor(3) as pool: list(pool.map(one, tried))
    return dict(groups=groups(rows1, f"balls_v{v}"), crop_retried=len(tried), crop_recovered=int(sum(right(r[f"crop_v{v}"], r) for r in tried)),
                crop_recovered_within_6=int(sum(right(r[f"crop_v{v}"], r) for r in tried if abs(r["t"]) <= 6)),
                crop_retried_within_6=sum(abs(r["t"]) <= 6 for r in tried))


# ------------------------------------------------------------------ pictures
def tile(im, centre, half, size, boxes, label, truth=None):
    pad = cv2.copyMakeBorder(im, half, half, half, half, cv2.BORDER_CONSTANT)
    x = int(np.clip(centre[0], 0, 1919)); y = int(np.clip(centre[1], 0, 1079))
    cr = cv2.resize(pad[y:y + 2 * half, x:x + 2 * half], (size, size), interpolation=cv2.INTER_AREA if 2 * half > size else cv2.INTER_CUBIC)
    s = size / (2 * half); at = lambda px, py: (int(round((px - x + half) * s)), int(round((py - y + half) * s)))
    if truth is not None: cv2.circle(cr, at(*truth[:2]), max(5, int(truth[2] / 2 * s)), (255, 0, 255), 2, cv2.LINE_AA)
    for d, colour in boxes:
        a = at(d["x"] - d["w"] / 2, d["y"] - d["h"] / 2); b = at(d["x"] + d["w"] / 2, d["y"] + d["h"] / 2)
        cv2.rectangle(cr, a, b, colour, 2)
        cv2.putText(cr, f"{d['conf']:.2f}", (a[0], max(12, a[1] - 3)), 0, .45, colour, 1, cv2.LINE_AA)
    cv2.putText(cr, label, (4, 15), 0, .45, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(cr, label, (4, 15), 0, .45, (0, 255, 255), 1, cv2.LINE_AA)
    return cr


def pictures(rows1, ims1, rows2, ims2):
    grid = []
    for i in range(len(kick_shots())):
        line = []
        for k in (-20, -10, 0, 10, 20):
            r = next((r for r in rows2 if r["shot"] == i and r["offset"] == k), None)
            if r is None: line.append(np.zeros((300, 300, 3), np.uint8)); continue
            b = r["balls"][0] if r["balls"] else None
            colour = (0, 255, 0) if b and b["conf"] >= DEFAULT else (0, 165, 255)
            line.append(tile(ims2[r["frame"]], (b["x"], b["y"]) if b else (960, 540), 200, 300, [(b, colour)] if b else [],
                             f"shot {i + 1} {k:+d}" + ("" if b else "  no ball")))
        grid.append(np.hstack(line))
    cv2.imwrite(str(HERE / "yamal_ball.jpg"), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 85])
    grid = []
    for v in VIEWS:
        line = []
        for k in (-20, 0, 20):
            r = next(r for r in rows1 if r["view"] == v and r["offset"] == k)
            boxes = [(d, (0, 255, 0) if d["conf"] >= DEFAULT else (0, 165, 255)) for d in r["balls"]]
            line.append(tile(ims1[v, k], r["truth"], 160, 420, boxes, f"{v} {k:+d}", (*r["truth"], r["diameter_px"])))
        grid.append(np.hstack(line))
    cv2.imwrite(str(HERE / "pulisic_ball.jpg"), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 85])


def sheets(rows1, ims1, rows2, ims2):
    """For checking by eye (work/ only): every far detection of test 1, and every best ball of test 2."""
    def save(name, tiles, n):
        while len(tiles) % n: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(WORK / name), np.vstack([np.hstack(tiles[i:i + n]) for i in range(0, len(tiles), n)]))
    far = []
    for r in rows1:
        for d in r["balls"]:
            if d["conf"] >= DEFAULT and np.hypot(d["x"] - r["truth"][0], d["y"] - r["truth"][1]) > 30:
                far.append(tile(ims1[r["view"], r["offset"]], (d["x"], d["y"]), 50, 200, [(d, (0, 255, 0))], f"{r['view']} {r['offset']:+d}"))
    if far: save("far1.jpg", far, 8)
    tiles = []
    for r in rows2:
        b = r["balls"][0] if r["balls"] else None
        if b is None: c = np.zeros((160, 160, 3), np.uint8); cv2.putText(c, f"{r['shot'] + 1} {r['offset']:+d}", (4, 15), 0, .45, (0, 255, 255), 1); tiles.append(c)
        else: tiles.append(tile(ims2[r["frame"]], (b["x"], b["y"]), max(40, int(b["w"] * 1.5)), 160, [(b, (0, 255, 0))], f"{r['shot'] + 1} {r['offset']:+d}"))
    for i in range(len(kick_shots())):
        save(f"eye2_shot{i + 1}.jpg", [t for r, t in zip(rows2, tiles) if r["shot"] == i], 7)


def main():
    video = Video()
    rows1, ims1 = test1(video); rows2, ims2 = test2()
    test3(rows1, ims1, rows2, ims2)
    pictures(rows1, ims1, rows2, ims2); sheets(rows1, ims1, rows2, ims2)
    compare = versions(rows1, ims1, rows2, ims2)
    v12 = older_full(rows1, ims1)
    secs = [r["seconds"] for r in rows1 + rows2]; crops = [r["crop_seconds"] for r in rows1 + rows2 if "crop_seconds" in r]
    out = dict(model=f"{MODEL}/{VERSION}", thresholds=dict(service_default=DEFAULT, low=ASK), calls_made=calls(),
               seconds_per_call=dict(full_median=med(secs), full_p90=round(float(np.percentile(secs, 90)), 3), crop_median=med(crops),
                                     note="round trip from this Mac through the helper, 3 calls at a time"),
               ball_diameter_px={v: dict(median=med([r["diameter_px"] for r in rows1 if r["view"] == v]),
                                         min=round(min(r["diameter_px"] for r in rows1 if r["view"] == v), 1),
                                         max=round(max(r["diameter_px"] for r in rows1 if r["view"] == v), 1)) for v in VIEWS},
               test1_pulisic=groups(rows1, "balls"), test2_yamal={str(t): score2(rows2, t) for t in THRESH},
               test3_crop=recovered(rows1, rows2), version_sample=compare, version12_test1=v12,
               test1_size_filtered={str(t): groups([dict(r, small=[d for d in r["balls"] if small(d)]) for r in rows1], "small")[str(t)] for t in THRESH},
               test2_size_filtered={str(t): score2([dict(r, small=[d for d in r["balls"] if small(d)]) for r in rows2], t, "small") for t in THRESH},
               test1_frames=rows1,
               test2_frames=[{k: v for k, v in r.items() if k != "players"} for r in rows2])
    hand = WORK.parent / "results.json"
    if hand.exists(): out.update({k: v for k, v in json.loads(hand.read_text()).items() if k.startswith("by_eye")})
    hand.write_text(json.dumps(out, indent=1, default=lambda o: o.item()))
    for t in THRESH:
        print("=== threshold", t)
        for k, v in out["test1_pulisic"][str(t)].items(): print(k, v)
        for row in out["test2_yamal"][str(t)]: print(row)
        for k, v in out["test3_crop"][str(t)].items(): print("crop", k, v)
    for v, o in out["version_sample"].items():
        for t, x in o.items(): print("version", v, t, x)
    for t in THRESH:
        print("size filtered", t)
        for k, v in out["test1_size_filtered"][str(t)].items(): print(k, v)
        for row in out["test2_size_filtered"][str(t)]: print(row)
    for t in THRESH:
        for k, v in out["version12_test1"]["groups"][str(t)].items(): print("v12", t, k, v)
    print({k: v for k, v in out["version12_test1"].items() if k != "groups"})
    print(out["seconds_per_call"], out["ball_diameter_px"], "calls", calls())


if __name__ == "__main__":
    main()
