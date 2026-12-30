"""SAM 3 with a text prompt on the same frames as run.py (same frame selection, truth projection and scoring).

From the project root, with a key helper running:
    KICK3D_KEYHELPER=http://127.0.0.1:PORT pipeline/workflow/.venv/bin/python -B experiments/ball/ball_model/run_sam3.py [trial|full|crops|report]
Answers are cached in experiments/ball/ball_model/work/sam3_cache; calls are logged in work/sam3_calls.jsonl (cap 600).
By-eye judgements (7fq5 has no true positions) are read from work/sam3_byeye.json, hand-marked kicker points from work/sam3_kicker.json."""
import base64, json, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
import run  # run.py in this folder: frames, truth, score, crop, tile
from run import HERE, ROOT, WORK, DEFAULT, VIEWS, client

CACHE = WORK / "sam3_cache"; CACHE.mkdir(parents=True, exist_ok=True)
LOG = WORK / "sam3_calls.jsonl"; CAP = 600
URL = "https://serverless.roboflow.com/sam3/concept_segment"
ASK, MAIN = 0.1, 0.5                     # asked of the service; 0.5 is SAM 3's own default, applied here
PROMPTS = ("soccer ball", "ball", "sports ball")
SIZE = (6, 60)                           # px, plausible ball box side


def calls(): return len(LOG.read_text().splitlines()) if LOG.exists() else 0


def ask(key, image, prompt):
    """-> {balls: boxes of every returned mask, in the sent picture's pixels; seconds}."""
    f = CACHE / f"{key}__{prompt.replace(' ', '_')}.json"
    if f.exists(): return json.loads(f.read_text())
    ok, jpg = cv2.imencode(".jpg", image(), [cv2.IMWRITE_JPEG_QUALITY, 95]); assert ok
    body = json.dumps({"image": {"type": "base64", "value": base64.b64encode(jpg.tobytes()).decode()}, "model_id": "sam3/sam3_final",
                       "prompts": [{"type": "text", "text": prompt}], "output_prob_thresh": ASK, "format": "polygon"}).encode()
    if not client.available("roboflow"): raise SystemExit("start the key helper and set KICK3D_KEYHELPER")
    for attempt in range(3):
        with run.LOCK:
            if calls() >= CAP: raise SystemExit("call cap reached")
            with LOG.open("a") as g: g.write(json.dumps(dict(t=time.time(), what=f.stem)) + "\n")
        t = time.time()
        try: status, _, raw = client.request("POST", URL, {"Content-Type": "application/json", "Accept": "application/json"}, body, 120)
        except client.KeyHelperError as e:
            if e.refused: raise
            status, raw = 0, str(e).encode()
        if status == 200:
            out = dict(balls=boxes(json.loads(raw)), seconds=round(time.time() - t, 3))
            f.write_text(json.dumps(out)); return out
        if 400 <= status < 500 and status != 429: raise SystemExit(f"refused: {status} {raw[:200]!r}")
        time.sleep(3)
    raise SystemExit(f"three failures on {key}: {status} {raw[:200]!r}")


def boxes(d):
    out = []
    for pr in d["prompt_results"]:
        for p in pr["predictions"]:
            pts = [q for m in (p.get("masks") or []) for q in m]
            if len(pts) < 3: continue
            a = np.array(pts, float); lo = a.min(0); hi = a.max(0)
            out.append(dict(x=float(lo[0] + hi[0]) / 2, y=float(lo[1] + hi[1]) / 2, w=float(hi[0] - lo[0]), h=float(hi[1] - lo[1]),
                            conf=round(float(p["confidence"]), 3)))
    return sorted(out, key=lambda b: -b["conf"])


def sized(balls_): return [d for d in balls_ if SIZE[0] <= max(d["w"], d["h"]) <= SIZE[1]]


def right(balls_, r, t):
    b = [d for d in balls_ if d["conf"] >= t]
    return bool(b) and bool(np.hypot(b[0]["x"] - r["truth"][0], b[0]["y"] - r["truth"][1]) <= 30)


def many(fn, jobs):
    with ThreadPoolExecutor(3) as pool: return list(pool.map(fn, jobs))


# ------------------------------------------------------------------ frames (as in run.py)
def pulisic():
    video = run.Video(); rows = [r for r in run.truth_rows() if r["in_picture"]]
    return rows, {(r["view"], r["offset"]): video.view(r["view"], r["offset"]).copy() for r in rows}


def yamal():
    rows = []
    for i, s in enumerate(run.kick_shots()):
        for k in run.STEPS:
            n = s["contact_frame"] + k
            if s["start"] <= n <= s["end"]:
                rows.append(dict(shot=i, angle=s["angle"], contact=s["contact_frame"], offset=k, frame=n, players=[]))
    return rows, run.read_frames(ROOT / f"video/{run.CLIP2}/source.f299.mp4", {r["frame"] for r in rows})


def key1(r): return f"t1_{r['view']}_{r['offset']}"


# ------------------------------------------------------------------ prompt trial
def trial_frames(rows):
    return [r for r in rows if r["offset"] in (-24, -4, 4, 24)]        # 4 per view


def trial(rows, ims):
    sub = trial_frames(rows); out = {}
    for p in PROMPTS:
        ans = many(lambda r: ask(key1(r), lambda: ims[r["view"], r["offset"]], p), sub)
        out[p] = dict(n_frames=len(sub), **{f"right_at_{t}": sum(right(a["balls"], r, t) for r, a in zip(sub, ans)) for t in (MAIN, ASK)},
                      **{f"right_at_{t}_size": sum(right(sized(a["balls"]), r, t) for r, a in zip(sub, ans)) for t in (MAIN, ASK)},
                      **{f"found_at_{t}": sum(any(d["conf"] >= t for d in a["balls"]) for a in ans) for t in (MAIN, ASK)})
    best = max(PROMPTS, key=lambda p: (out[p][f"right_at_{MAIN}"], out[p][f"right_at_{ASK}"]))
    return out, best


# ------------------------------------------------------------------ full run
def full(rows1, ims1, rows2, ims2, prompt):
    for r, a in zip(rows1, many(lambda r: ask(key1(r), lambda: ims1[r["view"], r["offset"]], prompt), rows1)):
        r["balls"], r["seconds"] = a["balls"], a["seconds"]
    for r, a in zip(rows2, many(lambda r: ask(f"t2_{r['frame']}", lambda: ims2[r["frame"]], prompt), rows2)):
        r["balls"], r["seconds"] = a["balls"], a["seconds"]


def pick(r, t=MAIN, field="balls", size=False):
    """The best-scoring mask (any size unless size=True). Close-up balls on 7fq5 are wider than 60 px."""
    b = r.get(field, [])
    return next((d for d in (sized(b) if size else b) if d["conf"] >= t), None)


def sheets(rows, ims, field, name, only=None):
    """work/ only: the best mask (any size) of every frame, one sheet per shot, for judging by eye. Orange: below 0.5."""
    for i in range(len(run.kick_shots())):
        tiles = []
        for r in sorted((r for r in rows if r["shot"] == i), key=lambda r: r["offset"]):
            if only and not only(r): continue
            b = pick(r, ASK, field); label = f"{i + 1} {r['offset']:+d}"
            if b is None:
                c = np.zeros((200, 200, 3), np.uint8); cv2.putText(c, label + " none", (4, 15), 0, .45, (0, 255, 255), 1); tiles.append(c)
            else:
                colour = (0, 255, 0) if b["conf"] >= MAIN else (0, 165, 255)
                tiles.append(run.tile(ims[r["frame"]], (b["x"], b["y"]), max(40, int(max(b["w"], b["h"]) * 1.5)), 200, [(b, colour)], label))
        if not tiles: continue
        while len(tiles) % 7: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(WORK / f"{name}_shot{i + 1}.jpg"), np.vstack([np.hstack(tiles[j:j + 7]) for j in range(0, len(tiles), 7)]))


def byeye():
    f = WORK / "sam3_byeye.json"
    return json.loads(f.read_text()) if f.exists() else None


# ------------------------------------------------------------------ crops
def kicker_point(marks, r):
    """marks: {shot: [[x, y] at contact-20, contact, contact+20]}, marked by hand."""
    m = np.array(marks[str(r["shot"] + 1)], float)
    return [float(np.interp(r["offset"], (-20, 0, 20), m[:, i])) for i in range(2)]


def crops(rows1, ims1, rows2, ims2, prompt):
    jobs = [(r, f"t3_{key1(r)}", ims1[r["view"], r["offset"]], r["truth"]) for r in rows1 if not right(sized(r["balls"]), r, MAIN)]
    marks = json.loads((WORK / "sam3_kicker.json").read_text())
    good = byeye()["yamal_full"]
    failed = [r for r in rows2 if not (pick(r) and r["offset"] in good[str(r["shot"] + 1)])]
    left = CAP - 5 - len(list(CACHE.glob("*.json"))) - sum(not (CACHE / f"{j[1]}__{prompt.replace(' ', '_')}.json").exists() for j in jobs)
    step = 1
    while len([r for r in failed if step == 1 or r["offset"] == 0 or (r["offset"] // 2) % step == 0]) > left: step += 1
    chosen = [r for r in failed if step == 1 or r["offset"] == 0 or (r["offset"] // 2) % step == 0]
    done = [r for r in failed if (CACHE / f"t3_t2_{r['frame']}__{prompt.replace(' ', '_')}.json").exists()]
    if done: chosen = done        # a rerun uses the frames already asked
    jobs += [(r, f"t3_t2_{r['frame']}", ims2[r["frame"]], kicker_point(marks, r)) for r in chosen]

    def one(job):
        r, key, im, centre = job
        big, (x0, y0) = run.crop(im, centre)
        a = ask(key, lambda: big, prompt)
        r["crop_balls"] = [dict(x=x0 + d["x"] / 2, y=y0 + d["y"] / 2, w=d["w"] / 2, h=d["h"] / 2, conf=d["conf"]) for d in a["balls"]]
        r["crop_centre"] = [float(centre[0]), float(centre[1])]; r["crop_seconds"] = a["seconds"]
    many(one, jobs)
    return step


# ------------------------------------------------------------------ report
def groups(rows, field):
    g = {"all": rows, "within 6 of strike": [r for r in rows if abs(r["t"]) <= 6], "the rest": [r for r in rows if abs(r["t"]) > 6]}
    for v in VIEWS:
        g[v] = [r for r in rows if r["view"] == v]; g[v + ", within 6"] = [r for r in g[v] if abs(r["t"]) <= 6]
    return {str(t): {k: run.score(x, field, t) for k, x in g.items()} for t in (MAIN, ASK)}


def report(rows1, ims1, rows2, ims2, prompt, trials):
    for r in rows1: r["small"] = sized(r["balls"])
    for r in rows2: r["small"] = sized(r["balls"])
    crop1 = {}
    for t in (MAIN, ASK):
        o = {}
        for name, sub in (("all", rows1), ("within 6 of strike", [r for r in rows1 if abs(r["t"]) <= 6]), *[(v, [r for r in rows1 if r["view"] == v]) for v in VIEWS]):
            failed = [r for r in sub if not right(r["small"], r, t)]; tried = [r for r in failed if "crop_balls" in r]
            o[name] = dict(n_frames=len(sub), full_right=len(sub) - len(failed), retried=len(tried),
                           recovered_by_crop=sum(right(sized(r["crop_balls"]), r, t) for r in tried),
                           right_full_or_crop=sum(right(r["small"], r, t) or right(sized(r.get("crop_balls", [])), r, t) for r in sub))
        crop1[str(t)] = o
    eye = byeye(); yam = None
    if eye:
        shots = range(len(run.kick_shots()))
        rowset = lambda i: [r for r in rows2 if r["shot"] == i]
        full_ok = {i: [r["offset"] for r in rowset(i) if pick(r) and r["offset"] in eye["yamal_full"][str(i + 1)]] for i in shots}
        full_ok_low = {i: [r["offset"] for r in rowset(i) if pick(r, ASK) and r["offset"] in eye["yamal_full"][str(i + 1)] + eye["yamal_full_low_only"][str(i + 1)]] for i in shots}
        crop_ok = {i: eye["yamal_crop"][str(i + 1)] for i in shots}
        crop_tried = [r for r in rows2 if "crop_balls" in r]
        near = lambda d: sum(abs(o) <= 6 for v in d.values() for o in v)
        total = lambda d: sum(map(len, d.values()))
        yam = dict(n_frames=len(rows2), n_shots=len(shots), n_frames_within_6=sum(abs(r["offset"]) <= 6 for r in rows2),
                   right_at_0_5=total(full_ok), right_at_0_1=total(full_ok_low), right_within_6_at_0_5=near(full_ok),
                   shots_right_at_contact_0_5=sum(0 in v for v in full_ok.values()), shots_right_at_contact_0_1=sum(0 in v for v in full_ok_low.values()),
                   right_at_0_5_size_filtered=sum(pick(r, size=True) is not None and pick(r, size=True) == pick(r) and r["offset"] in eye["yamal_full"][str(r["shot"] + 1)] for r in rows2),
                   shots_right_at_contact_0_5_size_filtered=sum(r["offset"] == 0 and pick(r, size=True) is not None and pick(r, size=True) == pick(r) and 0 in eye["yamal_full"][str(r["shot"] + 1)] for r in rows2),
                   frames_with_a_pick_0_5=sum(pick(r) is not None for r in rows2),
                   crop_retried=len(crop_tried), crop_recovered=total(crop_ok), crop_contact_retried=sum(r["offset"] == 0 for r in crop_tried),
                   crop_contact_recovered=sum(0 in v for v in crop_ok.values()),
                   per_shot=[dict(shot=i + 1, n=len(rowset(i)), right_full=len(full_ok[i]), at_contact=0 in full_ok[i],
                                  crop_recovered=len(crop_ok[i]), at_contact_full_or_crop=0 in full_ok[i] or 0 in crop_ok[i]) for i in shots])
    secs = [r["seconds"] for r in rows1 + rows2]; cs = [r["crop_seconds"] for r in rows1 + rows2 if "crop_seconds" in r]
    out = dict(model="sam3/sam3_final, concept_segment, text prompt", prompt=prompt, thresholds=dict(sam3_default=MAIN, low=ASK), size_px=SIZE,
               calls_made=calls(), seconds_per_call=dict(full_median=run.med(secs), full_p90=round(float(np.percentile(secs, 90)), 3),
                                                         crop_median=run.med(cs), note="round trip from this Mac through the helper, 3 calls at a time"),
               prompt_trial=trials, test1_pulisic=groups(rows1, "balls"), test1_size_filtered=groups(rows1, "small"),
               test1_crop_size_filtered=crop1, test2_yamal_by_eye=yam, by_eye_judgements=eye,
               test2_yamal={str(t): run.score2(rows2, t, "small") for t in (MAIN, ASK)},
               test1_frames=rows1, test2_frames=[{k: v for k, v in r.items() if k not in ("players", "small")} for r in rows2])
    (HERE / "results_sam3.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item()))
    picture(rows2, ims2)
    for name in ("test1_pulisic", "test1_size_filtered"):
        for t, g in out[name].items():
            for k, v in g.items(): print(name, t, k, v)
    for t, g in crop1.items():
        for k, v in g.items(): print("crop", t, k, v)
    print(json.dumps(yam)); print(out["seconds_per_call"], "calls", calls())


def picture(rows2, ims2):
    """Same layout as yamal_ball.jpg: best mask (any size) per frame."""
    grid = []
    for i in range(len(run.kick_shots())):
        line = []
        for k in (-20, -10, 0, 10, 20):
            r = next((r for r in rows2 if r["shot"] == i and r["offset"] == k), None)
            if r is None: line.append(np.zeros((300, 300, 3), np.uint8)); continue
            b = r["balls"][0] if r["balls"] else None
            colour = (0, 255, 0) if b and b["conf"] >= MAIN else (0, 165, 255)
            line.append(run.tile(ims2[r["frame"]], (b["x"], b["y"]) if b else (960, 540), 200, 300, [(b, colour)] if b else [],
                                 f"shot {i + 1} {k:+d}" + ("" if b else "  no ball")))
        grid.append(np.hstack(line))
    cv2.imwrite(str(HERE / "sam3_ball.jpg"), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(stage="report"):
    rows1, ims1 = pulisic()
    trials, prompt = trial(rows1, ims1)
    print(json.dumps(trials), "-> best:", prompt, "calls", calls())
    if stage == "trial": return
    rows2, ims2 = yamal()
    full(rows1, ims1, rows2, ims2, prompt)
    sheets(rows2, ims2, "balls", "sam3eye")
    print("full done: pulisic", len(rows1), "yamal", len(rows2), "calls", calls())
    if stage == "full": return
    step = crops(rows1, ims1, rows2, ims2, prompt)
    print("crop step on yamal", step, "calls", calls())
    sheets(rows2, ims2, "crop_balls", "sam3crop", only=lambda r: "crop_balls" in r)
    if stage == "crops": return
    report(rows1, ims1, rows2, ims2, prompt, trials)


if __name__ == "__main__":
    main(*sys.argv[1:])
