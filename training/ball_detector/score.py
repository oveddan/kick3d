"""The detector on clips it never saw.   KICK3D_KEYHELPER=... training/exp_unlabelled/.venv/bin/python -B training/ball_detector/score.py ask MODEL_ID TAG clip [clip ...]     (hosted; answers kept, never asked twice)
                                         pipeline/workflow/.venv/bin/python -B training/ball_detector/score.py report TAG clip [clip ...]                              (no network)
Truth: Pulisic, the 3D ball from its colour (ball_model's 123 pictures). Yamal, SAM 3's picks judged right by eye (ball_model's 206), the rest by eye on a sheet. Other clips,
SAM 3's filtered masks: AGREEMENT, not truth. Found = the most confident ball is within 30 px, or 0.4 of a ball for a bigger ball.
BALL_REF=v2 in front: against the redrawn boxes (labels_v2.json); the report is then report_TAG_ref2.json."""
import base64, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; W = HERE / "work"; ANS = W / "answers"; load = lambda p: json.loads(Path(p).read_text()); CUT = 0.5; REF2 = os.environ.get("BALL_REF") == "v2"
FILES = dict(yamal="video/7fq5-PfVlCg/source.f299.mp4", pulisic="video/pulisic-bicycle-kick.mp4"); START = dict(live=273, side=3206, front=2664)


def pictures(clip):
    E = load(HERE / "eye.json")["boxes"]; R = stored(clip)
    for r in R:
        if r["boxes"] and r["boxes"][0][0] is None and r["id"] in E: r["boxes"] = [(E[r["id"]], "match")]
    return R


def stored(clip):
    """[{id, frame, boxes [(box or None, kind)], contact, sam [masks of the whole picture or the crop]}]. boxes None: the ball's place is not known."""
    if clip in FILES:
        R = load(ROOT / "experiments/ball/ball_model/results_sam3.json"); out = []; side = lambda d: [d["x"] - d["w"] / 2, d["y"] - d["h"] / 2, d["x"] + d["w"] / 2, d["y"] + d["h"] / 2]
        if clip == "pulisic":
            for r in R["test1_frames"]: (x, y), e = r["truth"], r["diameter_px"] / 2; out.append(dict(id="pulisic_test_%s_%+d" % (r["view"], r["offset"]), frame=START[r["view"]] + r["offset"], group=r["view"], offset=r["offset"], boxes=[([x - e, y - e, x + e, y + e], "match")], contact=r["offset"] == 0, near=abs(r["t"]) <= 6, sam=[dict(box=side(d), conf=d["conf"]) for d in r["balls"]]))
            return out
        E = R["by_eye_judgements"]
        for r in R["test2_frames"]:
            s, o = str(r["shot"] + 1), r["offset"]; b = r["balls"][0] if o in E["yamal_full"][s] else r["crop_balls"][0] if o in E["yamal_crop"][s] and r.get("crop_balls") else None
            out.append(dict(id="yamal_%s_%+d" % (s, o), frame=r["frame"], group=s, offset=o, boxes=[(side(b) if b else None, "match")], contact=o == 0, near=abs(o) <= 6, sam=[dict(box=side(d), conf=d["conf"]) for d in r["balls"]]))
        return out
    sam = {k: v for f in (W / "sam").glob("*.json") for k, v in load(f)["found"].items()}; L = {r["id"]: r for r in load(W / ("labels_v2.json" if REF2 else "labels.json"))}; out = []; first = {}
    for r in load(W / "looks.json"):
        if r["clip"] == clip and r["t"] is not None and (r["shot"] not in first or abs(r["t"]) < abs(first[r["shot"]]["t"])): first[r["shot"]] = r
    keep = {r["id"] for r in first.values() if abs(r["t"]) <= .02}
    for r in load(W / "looks.json") + [r for r in L.values() if r["t"] is None and not r["boxes"]]:
        if r["clip"] == clip and (r["id"] in L or r["id"] in keep): out.append(dict(id=r["id"], frame=r["frame"], group=r["shot"], offset=r["t"], boxes=[tuple(b) for b in L[r["id"]]["boxes"]] if r["id"] in L else [(None, "match")], contact=r["id"] in keep, near=r["t"] is not None and abs(r["t"]) <= .1, sam=sam.get(r["id"], [])))
    return out


def grab(clip, rows):
    need = {r["frame"] for r in rows}; cap, out = cv2.VideoCapture(str(ROOT / FILES[clip])), {}
    for f in range(max(need) + 1):
        cap.grab()
        if f in need: out[f] = cap.retrieve()[1]
    return out


def asker(model):
    sys.path.insert(0, str(ROOT / "training/exp_unlabelled")); from shared import sdk; _, _, key = sdk(); import os, requests; url = os.environ["SERVERLESS_URL"] + "/" + model; s = requests.Session()
    def one(im):
        body = base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        for k in range(4):
            t = time.time()
            try: a = s.post(url, params=dict(api_key=key, confidence=5, overlap=50), data=body, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=120)
            except requests.RequestException: time.sleep(5 * (k + 1)); continue
            if a.status_code == 200: d = a.json(); return dict(balls=sorted((dict(box=[p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2], conf=round(p["confidence"], 3)) for p in d["predictions"]), key=lambda b: -b["conf"]), seconds=round(time.time() - t, 3), server=d.get("time"))
            if a.status_code in (403, 429) or 400 <= a.status_code < 500: raise SystemExit("HTTP %d for %s: %s" % (a.status_code, model, a.text[:300]))
            time.sleep(5 * (k + 1))
        raise SystemExit("no answer")
    return one


KICKER = {int(k): v for k, v in load(ROOT / "experiments/ball/ball_model/work/sam3_kicker.json").items()}
LOOK = {r["id"]: r for r in load(W / "looks.json")}
def crop_of(r):
    """x, y, side. The square the job knows without knowing the ball: round the kicker (six clips: the crops SAM 3 was asked on; Yamal: 640 px round hand-marked kicker points).
    Pulisic has no such points: 640 px with the true ball somewhere in the middle 60 %, not centred (kinder than life: the ball is always inside)."""
    c = clip_of(r)
    if c == "yamal": a = KICKER[int(r["group"])]; o = r["offset"]; x, y = (np.interp(o, (-20, 0, 20), [p[i] for p in a]) for i in (0, 1)); s = 640
    elif c == "pulisic": import zlib; g = np.random.default_rng(zlib.crc32(r["id"].encode())); b = r["boxes"][0][0]; s = 640; x, y = (b[0] + b[2]) / 2 + g.uniform(-.3, .3) * s, (b[1] + b[3]) / 2 + g.uniform(-.3, .3) * s
    elif r["id"] in LOOK: x, y, s = LOOK[r["id"]]["crop"]; return int(x), int(y), int(s)
    else: return 420, 0, 1080
    return int(np.clip(x - s / 2, 0, 1920 - s)), int(np.clip(y - s / 2, 0, 1080 - s)), s


def cropped(one):
    def f(im, r):
        x, y, s = crop_of(r); a = one(im[y:y + s, x:x + s])
        for b in a["balls"]: b["box"] = [b["box"][0] + x, b["box"][1] + y, b["box"][2] + x, b["box"][3] + y]
        return a
    return f


def ask(model, tag, clips):
    (ANS / tag).mkdir(parents=True, exist_ok=True); one = cropped(asker(model)) if tag.endswith("crop") else (lambda f: lambda im, r: f(im))(asker(model)); dump = lambda p, d: p.write_text(json.dumps(d)); dump(ANS / tag / "_model.json", dict(model=model))
    for c in clips:
        rows = [r for r in pictures(c) if not (ANS / tag / (r["id"] + ".json")).exists()]
        if not rows: continue
        ims = grab(c, rows) if c in FILES else None; get = lambda r: ims[r["frame"]] if ims else cv2.imread(str(W / "frames" / (r["id"] + ".jpg")))
        dump(ANS / tag / (rows[0]["id"] + ".json"), one(get(rows[0]), rows[0]))                  # the first call loads the model
        with ThreadPoolExecutor(4) as pool: list(pool.map(lambda r: dump(ANS / tag / (r["id"] + ".json"), one(get(r), r)), rows[1:]))
        print(c, len(rows), flush=True)


def hit(b, t):
    c = lambda q: np.array([(q[0] + q[2]) / 2, (q[1] + q[3]) / 2]); return np.linalg.norm(c(b) - c(t)) <= max(30, .4 * max(t[2] - t[0], t[3] - t[1]))


def judge(rows, answer, cut, eye):
    """eye: {picture id: True or False}, the best pick judged by eye where the ball's place is not known."""
    n = dict(pictures=0, found=0, near=0, near_found=0, contact=0, contact_found=0, unknown=0, no_ball_pictures=0, fired_on_no_ball=0, wrong_best=0, with_false_alarm=0, on_spare=0); miss = []
    for r in rows:
        b = [d for d in answer(r) if d["conf"] >= cut]; T = [t for t, k in r["boxes"] if k == "match"]; spare = [t for t, k in r["boxes"] if k == "spare"]
        if not T: n["no_ball_pictures"] += 1; n["fired_on_no_ball"] += bool(b); n["with_false_alarm"] += bool(b); continue
        if T[0] is None:
            ok = bool(b) and eye.get(r["id"])
            if b and ok is None: n["unknown"] += 1
            if clip_of(r) != "yamal" and not r["contact"]: continue
        else: ok = bool(b) and bool(hit(b[0]["box"], T[0])); n["with_false_alarm"] += any(not hit(d["box"], t) for d in b for t in [min([T[0]] + spare, key=lambda t: abs(d["box"][0] - t[0]) + abs(d["box"][1] - t[1]))])
        n["pictures"] += 1; n["found"] += bool(ok); n["near"] += r["near"]; n["near_found"] += bool(ok) and r["near"]; n["contact"] += r["contact"]; n["contact_found"] += bool(ok) and r["contact"]; n["wrong_best"] += bool(b) and not ok; n["on_spare"] += bool(b) and not ok and any(hit(b[0]["box"], t) for t in spare)
        if T[0] is None: n["with_false_alarm"] += bool(b) and not ok
        if not ok: miss.append(dict(id=r["id"], best=b[0] if b else None, size=None if T[0] is None else [round(T[0][2] - T[0][0]), round(T[0][3] - T[0][1])]))
    return n, miss


clip_of = lambda r: r["id"].split("_")[0]


def report(tag, clips):
    import sheet; eye = {}; out = {}; T = []
    for c in clips:
        rows = pictures(c); own = {r["id"]: load(ANS / tag / (r["id"] + ".json")) for r in rows if (ANS / tag / (r["id"] + ".json")).exists()} if tag != "sam" else {r["id"]: dict(balls=sorted(r["sam"], key=lambda d: -d["conf"]), seconds=None) for r in rows}
        rows = [r for r in rows if r["id"] in own]; out[c] = {}
        for cut in (.3, .5, .7): out[c][str(cut)], miss = judge(rows, lambda r: own[r["id"]]["balls"], cut, eye); out[c]["misses_%s" % cut] = miss
        s = [a["seconds"] for a in own.values() if a["seconds"]]; out[c]["seconds_median"] = round(float(np.median(s)), 3) if s else None; print(c, json.dumps(out[c][str(CUT)]), out[c]["seconds_median"])
        if tag != "sam":
            ims = grab(c, rows) if c in FILES else {}
            for r in rows:
                b = [d for d in own[r["id"]]["balls"] if d["conf"] >= .3][:1]; t = r["boxes"][0][0] if r["boxes"] else None
                if (t is None and r["boxes"]) or (b and t and not hit(b[0]["box"], t)) or (t and not b) or (b and not r["boxes"]):
                    q = b[0]["box"] if b else t or [900, 480, 1020, 600]; e = max(110, 4 * max(q[2] - q[0], q[3] - q[1])); p = W / "frames" / (r["id"] + ".jpg")
                    if r["frame"] in ims and not p.exists(): cv2.imwrite(str(p), ims[r["frame"]])          # test pictures: for the sheet only, never in labels.json
                    T.append((r["id"], [(q[0] + q[2] - e) / 2, (q[1] + q[3] - e) / 2, e], [(d["box"], (0, 165, 255), "%.2f" % d["conf"]) for d in b] + ([(t, (0, 255, 0), "true")] if t else [])))
    if T: sheet.tiles(T, "misses_%s%s.jpg" % (tag, "_ref2" if REF2 else ""), 12, 165)
    (W / ("report_%s%s.json" % (tag, "_ref2" if REF2 else ""))).write_text(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    ask(sys.argv[2], sys.argv[3], sys.argv[4:]) if sys.argv[1] == "ask" else report(sys.argv[2], sys.argv[3:])
