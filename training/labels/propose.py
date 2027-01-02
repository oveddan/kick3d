"""Propose the joints for every picture of pictures.json. From the project folder, with ViTPose's environment:

    P="pipeline/workflow/.venv/bin/python -B training/labels/propose.py"
    $P check                                                          # free: the flag rule against the 36 hand-marked pictures -> check36.json
    $P vit                                                            # free, local: ViTPose+ huge -> work/vit.json
    KICK3D_KEYHELPER=http://127.0.0.1:8798 $P sam [--limit N]         # paid, $0.02 a call: SAM 3D Body, as is and mirrored -> work/answers/ (never pays twice)
    $P feet                                                           # free, local: whole-body ViTPose, toes and heels -> work/feet.json
    $P join                                                           # free -> proposals.json
    $P shortlist                                                      # free, once: the about 40 pictures the page asks for -> shortlist.json
    $P sides                                                          # free, once: the at most 80 pictures of the sides check -> sides_list.json
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]      # select.py would hide Python's own "select"
import base64  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = HERE.parents[1]
sys.path += [str(HERE / "lib"), str(ROOT / "tools/keyhelper")]
import models as M  # noqa: E402
from pose import COCO, Pose, WholeBody, ask as ask_pose, ask_feet  # noqa: E402

J = lambda p: json.loads(Path(p).read_text())
URL, PRICE, CAP = "https://queue.fal.run/fal-ai/sam-3/3d-body", 0.02, 18.00
WORK, ANS = HERE / "work", HERE / "work/answers"
LOCK, STOP = threading.Lock(), threading.Event()
FPS = {c: d["fps"] for c, d in J(HERE / "shots.json")["clips"].items()}
pictures = lambda: J(HERE / "pictures.json")["pictures"]


def vit():
    pose, out = Pose(), {}
    for p in pictures():
        im = cv2.imread(str(HERE / "crops" / (p["id"] + ".png")))[:, :, ::-1]
        a, k = np.array(p["crop"][:2], float), p["scale"]
        box = (np.array(p["box"]) - [*a, *a]) * k
        turn, xy, s = ask_pose(pose, im, box, always=False)
        out[p["id"]] = dict(turn=turn, xy=np.round((xy + 0.5) / k - 0.5 + a, 2).tolist(), conf=np.round(s, 3).tolist())
    (WORK / "vit.json").write_text(json.dumps(out))
    print(len(out), "pictures; turned:", sum(v["turn"] != 0 for v in out.values()))


def feet():
    whole, out, V = WholeBody(), {}, J(WORK / "vit.json")
    for p in pictures():
        im = cv2.imread(str(HERE / "crops" / (p["id"] + ".png")))[:, :, ::-1]
        a, k = np.array(p["crop"][:2], float), p["scale"]
        turn, xy, s = ask_feet(whole, im, (np.array(p["box"]) - [*a, *a]) * k, V[p["id"]]["turn"])
        out[p["id"]] = dict(turn=turn, xy=np.round((xy + 0.5) / k - 0.5 + a, 2).tolist(), conf=np.round(s, 3).tolist())
    (WORK / "feet.json").write_text(json.dumps(out))
    print(len(out), "pictures; turned:", sum(v["turn"] != 0 for v in out.values()))


# ---------------------------------------------------------------- SAM 3D Body
def paid():
    f = WORK / "cost.log"
    return sum(json.loads(x)["cost"] for x in f.read_text().splitlines()) if f.exists() else 0.0


def call(method, url, body=None):
    import client
    st, _, raw = client.request(method, url, {"Accept": "application/json", "Content-Type": "application/json"}, body, 120)
    try:
        return st, json.loads(raw or b"{}")
    except ValueError:
        return st, {"error_text": raw.decode("utf8", "replace")[:500]}


def slim(res):
    """numbers only: no links to files"""
    m = res["metadata"]
    keep = ("person_id", "bbox", "focal_length", "pred_cam_t", "keypoints_2d", "keypoints_3d")
    return {"metadata": {"keypoint_names": m["keypoint_names"], "people": [{k: p[k] for k in keep if k in p} for p in m["people"]]}}


def one(p, mirrored):
    jid = p["id"] + ("__mirrored" if mirrored else "")
    path = ANS / (jid + ".json")
    rec = J(path) if path.exists() else {"id": jid}
    if rec.get("ok") or STOP.is_set():
        return
    try:
        if "status_url" not in rec.get("submit", {}):
            im = cv2.imread(str(HERE / "crops" / (p["id"] + ".png")))
            a, k = np.array(p["crop"][:2], float), p["scale"]
            x0, y0, x1, y1 = np.round((np.array(p["box"]) - [*a, *a]) * k).astype(int)
            mask = np.zeros(im.shape[:2], np.uint8)
            mask[max(0, y0):y1, max(0, x0):x1] = 255          # his box: tells the model which player, no outline is known
            if mirrored:
                im, mask = im[:, ::-1], mask[:, ::-1]
            uri = lambda ext, pic, *o: "data:image/%s;base64," % ("jpeg" if ext == ".jpg" else "png") + base64.b64encode(cv2.imencode(ext, pic, *o)[1].tobytes()).decode()
            body = json.dumps({"image_url": uri(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95]), "mask_url": uri(".png", mask), "export_meshes": False,
                               "include_3d_keypoints": True, "include_mhr_params": False}).encode()
            with LOCK:
                if paid() + PRICE > CAP + 1e-9:
                    STOP.set()
                    print("cap of $%.2f reached" % CAP, flush=True)
                    return
                with open(WORK / "cost.log", "a") as f:
                    f.write(json.dumps({"id": jid, "cost": PRICE, "t": round(time.time())}) + "\n")
            st, sub = call("POST", URL, body)
            if st >= 300 or "status_url" not in sub:
                if "keyhelper" in sub or st == 429:              # it never reached fal: not paid
                    with LOCK, open(WORK / "cost.log", "a") as f:
                        f.write(json.dumps({"id": jid, "cost": -PRICE, "why": "refused, not paid"}) + "\n")
                raise RuntimeError("submit refused, HTTP %s: %s" % (st, json.dumps(sub)[:300]))
            rec["submit"] = sub
            path.write_text(json.dumps(rec))
        t0, wait = time.time(), 20            # the helper counts every request, also "is it ready?": ask seldom (it took about 25 s)
        while True:
            time.sleep(wait)
            wait = 8
            st, status = call("GET", rec["submit"]["status_url"])
            if st >= 300:
                raise RuntimeError("status HTTP %s: %s" % (st, json.dumps(status)[:300]))
            if status.get("status") == "COMPLETED":
                break
            if time.time() - t0 > 600:
                raise RuntimeError("timeout")
        st, res = call("GET", rec["submit"]["response_url"])
        if st >= 300 or "metadata" not in res:
            raise RuntimeError("result HTTP %s: %s" % (st, json.dumps(res)[:300]))
        path.write_text(json.dumps({"id": jid, "ok": True, "result": slim(res)}))
    except Exception as error:  # noqa: BLE001  (one bad picture must not lose the others)
        with LOCK:
            with open(WORK / "failed.log", "a") as f:
                f.write(json.dumps({"id": jid, "error": str(error)[:400]}) + "\n")
            print(jid, "FAILED", str(error)[:300], flush=True)
            FAILS.append(jid)
            if len(FAILS) >= 6 or "used up" in str(error):
                STOP.set()


FAILS = []


def sam():
    import client
    if not client.available("fal"):
        raise SystemExit("no key helper with a fal key; set KICK3D_KEYHELPER")
    ANS.mkdir(parents=True, exist_ok=True)
    jobs = [(p, m) for p in sorted(pictures(), key=lambda p: p["split"] == "test") for m in (False, True)]      # training pictures first
    done = lambda p, m: (lambda f: f.exists() and J(f).get("ok"))(ANS / (p["id"] + ("__mirrored" if m else "") + ".json"))
    todo = [j for j in jobs if not done(*j)]
    if "--only" in sys.argv:
        todo = [j for j in todo if j[0]["id"] in sys.argv[sys.argv.index("--only") + 1].split(",")]
    if "--limit" in sys.argv:
        todo = todo[:int(sys.argv[sys.argv.index("--limit") + 1])]
    print("%d calls to make, $%.2f spent so far" % (len(todo), paid()), flush=True)
    with ThreadPoolExecutor(24) as ex:
        list(ex.map(lambda j: one(*j), todo))
    print("answered %d of %d; $%.2f spent; %d failed" % (sum(bool(done(*j)) for j in jobs), len(jobs), paid(), len(FAILS)))


# ---------------------------------------------------------------- the proposal
def stored():
    """{(clip, frame, mirrored): (answer, crop corner, sent width)}: answers bought by earlier steps for the same video frame (another crop, an outline
    instead of a box). Points are carried over in video pixels."""
    out = {}
    for folder, clip in (("experiments/body/baseline/sam3d/out_kick", "pulisic"), ("pipeline/ronaldo/auto", "ronaldo")):
        for e in J(ROOT / folder / "index.json")["entries"]:
            f = ROOT / folder / "raw" / (e["id"] + ".json")
            if f.exists() and e["sent"][0] == e["crop"][2] - e["crop"][0] and J(f).get("result"):
                out[clip, e["frame"], False] = (f, e["crop"])
            f = ROOT / "experiments/body/sam3d_confidence/answers" / (e["id"] + "__mirrored.json")
            if clip == "pulisic" and f.exists() and J(f).get("ok"):
                out[clip, e["frame"], True] = (f, e["crop"])
    return out


def join():
    V, F, out, old = J(WORK / "vit.json"), J(WORK / "feet.json"), [], stored()
    for p in pictures():
        a, k, centre = np.array(p["crop"][:2], float), p["scale"], np.array(p["box"]).reshape(2, 2).mean(0)

        def read(m):
            f = ANS / (p["id"] + ("__mirrored" if m else "") + ".json")
            if f.exists() and J(f).get("ok"):
                return M.read_sam(J(f)["result"], a, k, p["sent"][0], centre, m)
            if (p["clip"], p["frame"], m) in old:
                f, c = old[p["clip"], p["frame"], m]
                return M.read_sam(J(f)["result"], np.array(c[:2], float), 1.0, c[2] - c[0], centre, m)
        s, v, w = read(False) or read(True), V[p["id"]], F[p["id"]]
        body = dict(zip(COCO, v["xy"]))
        tall = s["tall"] if s else M.height(body)
        joints, small, flags = M.join(body, dict(zip(COCO, v["conf"])), s and s["xy"], tall, w["xy"], w["conf"])
        for n in M.NAMES:                                        # nothing outside the video frame
            if n in joints and not (0 <= joints[n]["xy"][0] < 1920 and 0 <= joints[n]["xy"][1] < 1080):
                joints[n]["flags"].append("outside the picture")
        rnd = lambda x, d: None if x is None else round(float(x), d)
        js = {n: dict(xy=[rnd(c, 1) for c in q["xy"]], source=q["source"], conf=rnd(q["conf"], 2), apart=rnd(q["apart"], 1), flags=q["flags"]) for n, q in joints.items()}
        neck = [round((js["left_shoulder"]["xy"][i] + js["right_shoulder"]["xy"][i]) / 2, 1) for i in (0, 1)]
        out.append(dict(id=p["id"], clip=p["clip"], split=p["split"], tall=round(tall, 1), turn=90 * v["turn"], joints=js, neck=neck, picture_flags=flags, sam3d=bool(s),
                        extra={n: dict(xy=[rnd(c, 1) for c in q["xy"]], source=q["source"], conf=rnd(q["conf"], 2)) for n, q in small.items()}, when=abs(p["offset"]) / FPS[p["clip"]],
                        score=sum(bool(q["flags"]) for q in js.values())))
    for q in out:
        q["queue"] = "flagged" if q["score"] or q["picture_flags"] else "rest"
    order = {"flagged": 0, "rest": 1}                             # the flags miss too much (check36.json), so he is shown every picture
    out.sort(key=lambda q: (order[q["queue"]], -q["score"], q.pop("when"), q["id"]))
    (HERE / "proposals.json").write_text(json.dumps(dict(note="Made by propose.py join. Points are video pixels. In the order he sees them.",
        thresholds=dict(models_apart=M.APART, unsure_below=M.LOW_CONF, foot_models_apart=M.FOOT_APART, toe_reach=M.TOE_REACH, heel_reach=M.HEEL_REACH), names=M.NAMES, pictures=out), indent=0) + "\n")
    count = lambda key: {c: sum(q["clip"] == c and key(q) for q in out) for c in sorted({q["clip"] for q in out})}
    print(len(out), "pictures", {k: sum(q["queue"] == k for q in out) for k in order})
    print("flagged", count(lambda q: q["queue"] == "flagged"), "of", count(lambda q: True))
    print("with a SAM 3D Body answer:", sum(q["sam3d"] for q in out))
    print("flagged joints per flagged picture, median", np.median([q["score"] for q in out if q["score"]]), "legs swapped", sum("sides: legs" in q["picture_flags"] for q in out))


def shortlist():
    """About 40 pictures worth his time -> shortlist.json. Written once: an existing list is kept, so the page stays the same."""
    path, want = HERE / "shortlist.json", 40
    if path.exists():
        raise SystemExit("shortlist.json exists; delete it first to choose again")
    score, shots = {q["id"]: q["score"] for q in J(HERE / "proposals.json")["pictures"]}, {}
    for p in pictures():
        shots.setdefault((p["clip"], p["shot"]), []).append(p)
    nearest = lambda P: min(P, key=lambda p: (abs(p["offset"]), p["offset"]))
    out = []
    for (clip, _), P in shots.items():                            # the demo clip: contact, the one before, the one after
        if clip == "yamal":
            c = nearest(P)
            out.append((c, "yamal contact"))
            out += [(nearest(Q), "yamal " + w) for w, Q in (("before", [p for p in P if p["offset"] < c["offset"]]), ("after", [p for p in P if p["offset"] > c["offset"]])) if Q]
    out += [(nearest(P), "seriea contact") for (clip, _), P in shots.items() if clip == "seriea"]
    fill = [nearest(P) for (clip, _), P in shots.items() if clip not in ("yamal", "seriea")]
    fill = sorted((p for p in fill if p["split"] == "train"), key=lambda p: (-score[p["id"]], p["id"]))
    out += [(p, "fill") for p in fill[:max(0, want - len(out))]]
    path.write_text(json.dumps(dict(note="The default queue of the page, in this order. Made once by propose.py shortlist.",
                                    pictures=[dict(id=p["id"], clip=p["clip"], shot=p["shot"], offset=p["offset"], split=p["split"], why=w) for p, w in out]), indent=1) + "\n")
    print(len(out), "pictures")
    for p, w in out:
        print(p["id"], p["offset"], p["split"], w, score[p["id"]])


def sides_list():
    """At most 80 training pictures whose left and right may be the wrong way round -> sides_list.json. Written once, like the short list."""
    path, src, most = HERE / "sides_list.json", ROOT / "training/pose_finetunes/v5/sides_all.json", 80
    if path.exists():
        raise SystemExit("sides_list.json exists; delete it first to choose again")
    train = {p["id"]: p for p in pictures() if p["split"] == "train"}
    first, behind = [], {}
    if src.exists():
        for r in J(src)["pictures"]:
            if r["id"] not in train:
                continue
            t, s = r.get("truth"), r.get("stock") or {}
            t = t if isinstance(t, dict) else {}              # a text there says why 3D could not settle it
            if any(t.values()):
                first.append((0, r["id"], "3D check disagrees"))
            elif s.get("all"):
                first.append((1, r["id"], "stock model disagrees, whole body"))
            elif any(s.values()):
                first.append((2, r["id"], "stock model disagrees, arms or legs"))
            elif r["view"] == "behind":
                behind.setdefault(r["clip"], []).append((not r.get("view_disagrees"), not r["upright"], r["id"]))
    else:
        print("training/pose_finetunes/v5/sides_all.json is missing: using this folder's own left/right flag only")
        first = [(0, q["id"], "own flag") for q in J(HERE / "proposals.json")["pictures"] if q["id"] in train and any(f.startswith("sides") for f in q["picture_flags"])]
    out = [(i, w) for _, i, w in sorted(first)][:most]
    queues = [[("%s" % i, "seen from behind") for _, _, i in sorted(v)] for _, v in sorted(behind.items())]
    while len(out) < most and any(queues):                        # one from each clip in turn
        out += [q.pop(0) for q in queues if q][:most - len(out)]
    path.write_text(json.dumps(dict(note="The sides check (/?q=sides), in this order. Made once by propose.py sides.", pictures=[dict(id=i, clip=train[i]["clip"], why=w) for i, w in out]), indent=1) + "\n")
    from collections import Counter
    print(len(out), "pictures", dict(Counter(train[i]["clip"] for i, _ in out)), dict(Counter(w for _, w in out)))


def check():
    """The rule on the 36 hand-marked pictures, twice: with the stored SAM 3D Body answers, and as if there were none (most pictures). The marks are only read."""
    ent = {e["id"]: e for e in J(ROOT / "experiments/body/baseline/sam3d/out_kick/index.json")["entries"]}
    H = J(ROOT / "handmarks/score/predictions.json")["pictures"]
    pose, whole, rows = Pose(), WholeBody(), {"with_sam3d": [], "without_sam3d": []}
    for f in J(ROOT / "handmarks/frames.json")["frames"]:
        i = f["id"]
        e, c = ent[i], f["crop"][:2]
        im, box = cv2.imread(str(ROOT / "handmarks/crops" / (i + ".png")))[:, :, ::-1], np.array(f["box"], float) - [*c, *c]
        turn, xy, s = ask_pose(pose, im, box, always=False)
        _, fxy, fs = ask_feet(whole, im, box, turn)
        w, centre = e["crop"][2] - e["crop"][0], np.array(e["person_box"]).reshape(2, 2).mean(0)
        a = M.read_sam(J(ROOT / f"experiments/body/baseline/sam3d/out_kick/raw/{i}.json")["result"], np.array(e["crop"][:2]), 1, w, centre)
        body, d = dict(zip(COCO, xy + c)), J(ROOT / f"handmarks/marks/{i}.json")
        marks = {n: q for n, q in d["marks"].items() if q["stage"] == 2 and n != "head"}
        marks.update(d["blind"]["marks"])
        for mode, R in rows.items():
            sam = a if mode == "with_sam3d" else None
            joints, _, pic = M.join(body, dict(zip(COCO, s)), sam and sam["xy"], sam["tall"] if sam else M.height(body), fxy + c, fs)
            for n, q in marks.items():
                if q["status"] != "placed":
                    continue
                n = n.replace("toe", "big_toe")
                if i in ("live_-012", "side_-014") and n.split("_")[-1] in ("ankle", "toe"):       # two slips in the marks, as in experiments/body/heels/measure.py
                    n = M.swap(n)
                R.append(dict(picture=i, joint=n, error=round(100 * float(np.linalg.norm(joints[n]["xy"] - [q["x"], q["y"]])) / H[i]["H_px"], 1), flags=joints[n]["flags"],
                              picture_flagged=bool(pic or any(j["flags"] for j in joints.values()))))
    out = {}
    for mode, all_rows in rows.items():
        out[mode] = {}
        for name, kinds in (("ankles", ["ankle"]), ("toes", ["toe"]), ("other joints", ["knee", "wrist", "elbow", "shoulder", "hip"]), ("all", None)):
            R = [r for r in all_rows if kinds is None or r["joint"].split("_")[-1] in kinds]
            miss, flag = [r["error"] > 10 for r in R], [bool(r["flags"]) for r in R]
            out[mode][name] = dict(joints=len(R), median_error=round(float(np.median([r["error"] for r in R])), 1), misses=sum(miss), flagged=sum(flag),
                                   misses_flagged=sum(m and g for m, g in zip(miss, flag)), misses_in_flagged_pictures=sum(m and r["picture_flagged"] for m, r in zip(miss, R)))
            print(mode, name, out[mode][name])
        out[mode]["pictures_flagged"] = len({r["picture"] for r in all_rows if r["picture_flagged"]})
        print(mode, "pictures flagged", out[mode]["pictures_flagged"])
    (HERE / "check36.json").write_text(json.dumps(dict(summary=out, unflagged_misses={k: [r for r in R if r["error"] > 10 and not r["flags"]] for k, R in rows.items()}, rows=rows), indent=1) + "\n")


if __name__ == "__main__":
    {"check": check, "vit": vit, "feet": feet, "sam": sam, "join": join, "shortlist": shortlist, "sides": sides_list}[sys.argv[1]]()
