"""Part A: models against the joints a person checked (training/labels/corrections, status done), and against all 36 hand-marked Pulisic pictures.
    export KICK3D_KEYHELPER=http://127.0.0.1:8798 ; PY="training/exp_unlabelled/.venv/bin/python -B"
    $PY training/pose_finetunes/v10/checked.py ask vitpose | stock | runC | a | b | c   answers are kept in work/checked and never asked twice (vitpose: the local service)
    $PY training/pose_finetunes/v10/checked.py score his | fixed [c | d]                     no network -> checked_his.json (his labels as he left them), checked_fixed.json (after a model's fixes, training/labels/corrections now)"""
import base64, collections, importlib.util as U, json, shutil, sys, urllib.request
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; W = HERE / "work/checked"; argv = sys.argv; sys.argv = ["evaluate.py", "none", ""]
spec = U.spec_from_file_location("v3_evaluate", ROOT / "training/pose_finetunes/v3/evaluate.py"); E = U.module_from_spec(spec); spec.loader.exec_module(E); np, cv2, load = E.np, E.cv2, E.load
P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}; Q = {q["id"]: q for q in load(ROOT / "training/labels/proposals.json")["pictures"]}; WHICH = argv[2] if argv[1:2] == ["score"] and len(argv) > 2 else "his"; COR = {f.stem: load(f) for f in sorted((ROOT / dict(his="training/labels/corrections_backup_20261224_1235_before_ai_fixes", fixed="training/labels/corrections")[WHICH]).glob("*.json"))}; SHORT = {q["id"] for q in load(ROOT / "training/labels/shortlist.json")["pictures"]} | {"pulisic_low_03650", "yamal_7_03192"}; DONE = [i for i, c in COR.items() if c["status"] == "done" and i in SHORT]; assert len(DONE) == 41      # the pictures finished before this job. Six side-swapped ones he finished later were picked BECAUSE ViTPose was wrong, so they are not scored
HM = {f["id"]: f for f in load(ROOT / "handmarks/frames.json")["frames"]}; HP = load(ROOT / "handmarks/score/predictions.json")["pictures"]
J = [s + j for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left_", "right_")]; other = lambda n: n.replace("left", "X").replace("right", "left").replace("X", "right"); COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", *J]
GROUPS = dict(ankles=("ankle",), toes=("toe",), knees_hips=("knee", "hip"), upper_body=("shoulder", "elbow", "wrist"), head=("nose", "eye", "ear"), shoulders_to_ankles=("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
MODELS = ["vitpose", "stock", "runC", "a", "b"] + dict(c=["c"], d=["c", "d"] + ["d2"] * (W / "d2").exists(), d2=["c", "d", "d2"]).get(argv[-1], []); crop = lambda i: cv2.imread(str(ROOT / "training/labels/crops" / (i + ".png"))); hcrop = lambda i: cv2.imread(str(ROOT / "handmarks/crops" / (i + ".png")))


def box(i): p = P[i]; return ((np.array(p["box"]).reshape(2, 2) - p["crop"][:2]) * p["scale"]).ravel()
def hbox(i): f = HM[i]; return (np.array(f["box"], float).reshape(2, 2) - f["crop"][:2]).ravel()


def ask(m):
    jobs = [(crop(i), W / m / (i + ".json"), box(i)) for i in DONE] + [(hcrop(i), W / m / "hand" / (i + ".json"), hbox(i)) for i in HM]
    if m == "vitpose":
        def post(path, im, b, **k): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8782" + path, json.dumps(dict(items=[dict(image=base64.b64encode(cv2.imencode(".png", im)[1]).decode(), box=[float(v) for v in b], **k)])).encode(), {"Content-Type": "application/json"}), timeout=120).read())["items"][0]
        for im, f, b in jobs:
            if not f.exists(): a = post("/", im, b); E.dump(f, dict(body=a, toes=post("/toes", im, b, turn=a["people"][0]["turn"])))
        return print(len(jobs), "answers")
    for i in DONE:      # the same crop was asked before
        for f in {"stock": [ROOT / "training/pose_finetunes/v5/work/yamal/stock", ROOT / "training/pose_finetunes/v5/work/stock_train"], "runC": [ROOT / "training/pose_finetunes/v7/work/yamal"]}.get(m, []):
            if (f / (i + ".json")).exists() and not (W / m / (i + ".json")).exists(): (W / m).mkdir(parents=True, exist_ok=True); shutil.copy(f / (i + ".json"), W / m)
    model = E.STOCK if m == "stock" else "3d-sports/kick-pose-v7-1-rfdetr-keypoint-two-stage-t1" if m == "runC" else load(HERE / ("epochs_%s.json" % m))["parent"]["models"][0]["modelId"]
    E.CALLS = HERE / "work/calls.json"; E.run("checked_" + m, model, [(E.enc(im), f) for im, f, _ in jobs])


def answer(m, f, b):
    """{joint: xy}, pixels of the crop with 0 at the left edge, or None. RF-DETR: the highest score among boxes that fit his (IoU >= 0.3), as always."""
    a = load(f)
    if m != "vitpose": g = E.pick(a, b); return g and g[1]
    k = {n: np.array(v) + .5 for n, v in zip(COCO, a["body"]["people"][0]["xy"])}; T, A = np.array(a["toes"]["toes"]), np.array(a["toes"]["ankles"]); l, r = k["left_ankle"] - .5, k["right_ankle"] - .5
    if np.linalg.norm(A[0] - r) + np.linalg.norm(A[1] - l) < np.linalg.norm(A[0] - l) + np.linalg.norm(A[1] - r): T = T[::-1]      # a toe takes the side of the body model's ankle
    return dict(k, left_toe=T[0] + .5, right_toe=T[1] + .5)


COLS = [n for n in COCO if n not in J] + J + ["left_toe", "right_toe"]


def table(rows, M): return {g: {m: E.stats([r[m] for r in rows if r["joint"].split("_")[-1] in js]) for m in M} for g, js in GROUPS.items()}


def swapped(k, t, H):
    """sides.py's rule: exchanging the names of the whole picture fits at least 30 % better."""
    js = [n for n in J if n in t and other(n) in t and n in k]; e = lambda a, b: float(np.linalg.norm(k[b] - t[a]) / H * 100); return sum(e(n, other(n)) for n in js) < .7 * sum(e(n, n) for n in js)


def score():
    M = [m for m in MODELS if (W / m).exists() and all((W / m / (i + ".json")).exists() for i in DONE) and len(list((W / m / "hand").glob("*.json"))) == len(HM)]; rows, swap, lost, moves = [], collections.defaultdict(list), collections.defaultdict(list), []
    for i in DONE:
        p, c, H = P[i], COR[i]["joints"], Q[i]["tall"] * P[i]["scale"]; at = lambda v: (np.array(v) - p["crop"][:2] + .5) * p["scale"]; got = {m: answer(m, W / m / (i + ".json"), box(i)) for m in M}; got["proposal"] = {n.replace("big_", ""): at(j["xy"]) for n, j in Q[i]["joints"].items()}
        t = {n.replace("big_", ""): at(j["xy"]) for n, j in c.items() if j["state"] in ("seen", "hidden")}
        for n in COLS:
            if n not in t: continue
            j = c[n.replace("toe", "big_toe")]; d = float(np.linalg.norm(t[n] - got["proposal"][n]) / H * 100); r = dict(id=i, clip=p["clip"], joint=n, state=j["state"], moved=d > 0, **{m: None if k is None or n not in k else float(np.linalg.norm(k[n] - t[n]) / H * 100) for m, k in got.items()}); rows.append(r)
            if d > 0: moves.append([i, n, j["state"], round(d, 1)])
        for m, k in got.items():
            if k is None: lost[m].append(i)
            elif swapped(k, t, H): swap[m].append(i)
    MM = ["proposal", *M]; out = dict(units="median miss, % of his height; n joints; over10 = more than 10 % off", warning="Every joint he did not move agrees with ViTPose by construction.", clips={})
    for clip in dict.fromkeys(P[i]["clip"] for i in DONE):
        r = [x for x in rows if x["clip"] == clip]; ids = [i for i in DONE if P[i]["clip"] == clip]; st = collections.Counter(COR[i]["joints"][n.replace("toe", "big_toe")]["state"] for i in ids for n in COLS)
        out["clips"][clip] = dict(pictures=len(ids), trained_on_by_run_C=clip != "yamal", joints=dict(st), moved=sum(x["moved"] for x in r), seen_all=table([x for x in r if x["state"] == "seen"], MM), seen_moved=table([x for x in r if x["state"] == "seen" and x["moved"]], MM), seen_not_moved=table([x for x in r if x["state"] == "seen" and not x["moved"]], MM), hidden=table([x for x in r if x["state"] == "hidden"], MM), hidden_moved=sum(x["moved"] and x["state"] == "hidden" for x in r), swapped={m: [i for i in swap[m] if i in ids] for m in MM}, not_found={m: [i for i in lost[m] if i in ids] for m in MM}, moves=[x for x in moves if x[0] in ids], moved_rows=[{k: round(v, 1) if isinstance(v, float) else v for k, v in x.items()} for x in r if x["moved"]])
        pair = [x for x in r if x["state"] == "seen" and x["joint"] in J]; out["clips"][clip]["paired_shoulders_to_ankles_seen"] = {"%s_minus_%s" % (a, b): E.paired(pair, a, b) for a, b in (("runC", "stock"), ("a", "runC"), ("b", "runC"), ("a", "b"), ("c", "runC"), ("c", "a"), ("c", "b"), *((x, y) for x in ("d", "d2") for y in ("runC", "a", "b", "c")), ("d", "d2")) if a in M and b in M}
    # the 36 pictures he marked from nothing (blind): no proposal was shown, so ViTPose has no advantage here
    R = []; hs = collections.defaultdict(list); hl = collections.defaultdict(list)
    for i, f in HM.items():
        K, H = load(ROOT / "handmarks/marks" / (i + ".json"))["blind"]["marks"], HP[i]["H_px"]; t = {n: np.array([q["x"], q["y"]]) - f["crop"][:2] + .5 for n, q in K.items() if q["status"] == "placed"}
        for m in M:
            k = answer(m, W / m / "hand" / (i + ".json"), hbox(i)); a = [n for n in ("left_ankle", "right_ankle") if n in t]
            if k is None: hl[m].append(i)
            elif len(a) == 2 and sum(np.linalg.norm(k[other(n)] - t[n]) for n in a) < .7 * sum(np.linalg.norm(k[n] - t[n]) for n in a): hs[m].append(i)
            for n in t:
                x = next((r for r in R if r["id"] == i and r["joint"] == n), None)
                if x is None: x = dict(id=i, view=f["view"], joint=n); R.append(x)
                x[m] = None if k is None or n not in k else float(np.linalg.norm(k[n] - t[n]) / H * 100)
    g = lambda r: dict({q: {m: E.stats([x[m] for x in r if x["joint"].split("_")[-1] in js]) for m in M} for q, js in (("ankles", ("ankle",)), ("toes", ("toe",)))})
    out["hand_marked_36"] = dict(note="crop as shown to him, no turning; views other than front are in training at other frames", all=g(R), **{v: g([x for x in R if x["view"] == v]) for v in ("front", "live", "side")}, ankles_better_if_exchanged=dict(hs), not_found=dict(hl), paired_ankles={"%s_minus_%s" % (a, b): E.paired([x for x in R if x["joint"].endswith("ankle")], a, b) for a, b in (("runC", "stock"), ("vitpose", "runC"), ("a", "runC"), ("b", "runC"), ("a", "b"), ("c", "runC"), ("c", "a"), ("c", "b"), *((x, y) for x in ("d", "d2") for y in ("runC", "a", "b", "c")), ("d", "d2")) if a in M and b in M})
    if "d" in MODELS:
        def lean(i): b = HP[i]["body"]; h = np.add(b["left_hip"], b["right_hip"]) / 2; return float(abs(np.degrees(np.arctan2(b["head"][0] - h[0], h[1] - b["head"][1]))))      # pipeline/vitpose/run.py's
        out["hand_marked_36"]["lean"] = {i: round(lean(i)) for i in HM}; out["hand_marked_36"]["by_lean"] = {k: dict(pictures=len({x["id"] for x in q}), views=dict(collections.Counter(HM[i]["view"] for i in {x["id"] for x in q})), exchanged={m: sum(i in {x["id"] for x in q} for i in hs[m]) for m in M}, **g(q), paired_ankles={"d_minus_" + b: E.paired([x for x in q if x["joint"].endswith("ankle")], "d", b) for b in ("runC", "a", "b", "c") if "d" in M}) for k, f in (("over_40", lambda v: v > 40), ("rest", lambda v: v <= 40)) for q in [[x for x in R if f(lean(x["id"]))]]}
    E.dump(HERE / ("checked_%s%s.json" % (WHICH, "_d" if "d" in MODELS else "_c" if "c" in MODELS else "")), out); f = lambda s: "%s (%d)" % (s.get("median"), s["n"])
    for clip, o in out["clips"].items():
        print("\n##", clip, o["pictures"], o["joints"], "moved", o["moved"], "hidden moved", o["hidden_moved"], "swapped", {m: len(v) for m, v in o["swapped"].items()}, "lost", {m: len(v) for m, v in o["not_found"].items()}, o["paired_shoulders_to_ankles_seen"])
        for s in ("seen_all", "seen_moved", "hidden"): [print(s, q, {m: f(x) for m, x in v.items()}, "over10", {m: x.get("over10") for m, x in v.items()}) for q, v in o[s].items()]
    for v in ("all", "front", "live", "side"): print("HAND", v, {q: {m: f(x) for m, x in y.items()} for q, y in out["hand_marked_36"][v].items()})
    print(out["hand_marked_36"]["ankles_better_if_exchanged"], out["hand_marked_36"]["not_found"], out["hand_marked_36"]["paired_ankles"]); print(json.dumps([x for x in out["clips"]["yamal"]["moved_rows"]], indent=None))


if __name__ == "__main__": ask(argv[2]) if argv[1] == "ask" else score()
