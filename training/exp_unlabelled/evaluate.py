"""Run both trained models on data/eval and compare them on the tested joint, with the other body joints as the control. Rules: plan.md.

    uv run python evaluate.py predict --pair 2 --go      asks both models about every picture (paid inference); answers are kept in runs/answers/pair2
    uv run python evaluate.py score --pair 2             no network -> results_pair2.json and a table

--pair 1 is the first pair of trainings (its A never found the player), 2 the second, with early stopping off. The model ids are looked up from the training ids.

The confidence compared is the per-joint one in the answer. For RF-DETR keypoint models Roboflow's inference code fills it with sigmoid("findable").
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from shared import DATA, HERE, NAMES, RUNS, WHICH, dump, load, sdk

FOUND = 0.5                                  # a joint counts as detected at this confidence
MIN_IOU = 0.3                                # the prediction of him: the one that overlaps his labelled box best, at least this much
FEET = {"left_ankle", "right_ankle", "left_toe", "right_toe"}      # unlabelled in some pictures of both sets, so no control
BLOCK_S = 0.08                               # neighbouring pictures are near-copies: resample blocks of time, not pictures
REPS, SEED = 5000, 20261222
GROUPS = {"ronaldo": "B's unlabelled half (trained on by both)", "pulisic": "another clip, never trained on"}


def answers(pair):
    return RUNS / "answers" / ("pair%d" % pair)


def predict(pair, go, WHICH=WHICH):
    training = "training" if pair == 1 else "training2"
    st = load(RUNS / "state.json") if (RUNS / "state.json").exists() else {}
    names = [i["file_name"] for i in load(DATA / "eval/_annotations.coco.json")["images"]]
    if not go or any(not st.get(w, {}).get(training) for w in WHICH):
        print("would ask models %s about %d pictures each%s" % (" and ".join(WHICH).upper(), len(names), "" if all(st.get(w, {}).get(training) for w in WHICH) else "; there are no trainings yet")); return
    roboflow, rfapi, key = sdk()
    import requests
    from roboflow.config import SERVERLESS_URL
    ws = roboflow.Roboflow(api_key=key).workspace()
    for w in WHICH:
        run = rfapi.get_training(key, ws.url, st[w]["project"], st[w]["version"], training_id=st[w][training])
        if "end" in run and not run["end"]:
            raise SystemExit("STOP: the training of %s is still %s; try again later" % (w, run.get("status")))
        models = [m["modelId"] for m in run.get("models") or [] if m.get("modelId")]
        if len(models) != 1:
            raise SystemExit("STOP: training of %s is %s and has %d models, wanted one" % (w, run.get("status"), len(models)))
        out = answers(pair) / w
        if (out / "model.json").exists() and load(out / "model.json")["model_id"] != models[0]:
            raise SystemExit("STOP: %s holds answers of another model" % out)
        dump(out / "model.json", dict(model_id=models[0], model_type=run.get("modelType"), status=run.get("status")))

        def ask(name):
            if (out / (name + ".json")).exists():
                return
            # keypoint_confidence=0: otherwise the service may leave out the very joints we ask about. confidence is in percent
            r = requests.post("%s/%s" % (SERVERLESS_URL, models[0]), params=dict(api_key=key, confidence=10, keypoint_confidence=0),
                              files={"file": (name, (DATA / "eval" / name).read_bytes(), "image/jpeg")}, timeout=300)
            if r.status_code != 200:
                raise SystemExit("STOP: %s on %s: HTTP %d %s" % (w, name, r.status_code, r.text[:300]))
            dump(out / (name + ".json"), r.json())
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(ask, names))
        print(w, models[0], len(names), "answers")


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def read(answer, box):
    """-> {joint: (x, y, confidence)} for him, or None if the model did not find him. A joint left out of the answer has confidence 0."""
    box = box[0], box[1], box[0] + box[2], box[1] + box[3]
    best = max(answer.get("predictions") or [], default=None, key=lambda p: iou(corners(p), box))
    if best is None or iou(corners(best), box) < MIN_IOU:
        return None
    return {k["class"]: (float(k["x"]), float(k["y"]), float(k["confidence"])) for k in best.get("keypoints") or []}


def corners(p):
    return p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2


def table(clip, pair, WHICH=WHICH):
    """-> arrays over pictures both models found him in: conf, err (% of his height, nan if unlabelled or no position) [model, picture, joint]; labelled; block; counts"""
    d = load(DATA / "eval/_annotations.coco.json"); conf, err, lab, block, lost = [], [], [], [], {w: 0 for w in WHICH}; n = 0
    for im, a in zip(d["images"], d["annotations"]):
        if im["clip"] != clip: continue
        n += 1; got = [read(load(answers(pair) / w / (im["file_name"] + ".json")), a["bbox"]) for w in WHICH]
        for w, g in zip(WHICH, got): lost[w] += g is None
        if None in got: continue
        k = np.array(a["keypoints"], float).reshape(-1, 3); c, e = np.zeros((2, 16)), np.full((2, 16), np.nan)
        for m, g in enumerate(got):
            for j, name in enumerate(NAMES):
                x, y, p = g.get(name, (0, 0, 0)); c[m, j] = p
                if p > 0 and k[j, 2] > 0: e[m, j] = np.hypot(x - k[j, 0], y - k[j, 1]) / im["player_height_px"] * 100
        conf.append(c); err.append(e); lab.append(k[:, 2] > 0); block.append(int(np.floor(im["t"] / BLOCK_S)))
    if not conf: raise SystemExit("STOP: neither model found him in any %s picture" % clip)
    return np.array(conf).swapaxes(0, 1), np.array(err).swapaxes(0, 1), np.array(lab), np.array(block), dict(pictures=n, player_missed=lost)


def measures(conf, err, lab, pick):
    """Per joint, A minus B: mean confidence, detection rate; B minus A: median error. Then the tested joint's value less the controls' mean."""
    c, e, l = conf[:, pick], err[:, pick], lab[pick]; both = l & np.isfinite(e).all(0)
    mean = lambda v: (v * l).sum(0) / np.maximum(l.sum(0), 1)
    e = np.where(both, e, np.nan); med = np.array([[np.nanmedian(e[m, :, j]) if both[:, j].any() else np.nan for j in range(16)] for m in (0, 1)])
    r = dict(conf_a=mean(c[0]), conf_b=mean(c[1]), found_a=mean(c[0] >= FOUND), found_b=mean(c[1] >= FOUND), err_a=med[0], err_b=med[1])
    r.update(conf=r["conf_a"] - r["conf_b"], found=r["found_a"] - r["found_b"], err=r["err_b"] - r["err_a"])
    return r


def score_group(clip, joint, pair, models=WHICH):
    conf, err, lab, block, counts = table(clip, pair, models); j = NAMES.index(joint); ctl = [i for i, n in enumerate(NAMES) if n not in FEET and n != joint]
    one = measures(conf, err, lab, np.arange(len(lab))); rng = np.random.default_rng(SEED); ids = np.unique(block); where = {b: np.nonzero(block == b)[0] for b in ids}
    extra = lambda r, k: r[k][j] - np.nanmean(r[k][ctl]); boot = {k: [] for k in ("conf", "found", "err")}; raw = {k: [] for k in boot}
    for _ in range(REPS):
        r = measures(conf, err, lab, np.concatenate([where[b] for b in rng.choice(ids, len(ids))]))
        for k in boot: boot[k].append(extra(r, k)); raw[k].append(r[k])
    ci = lambda v: [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])] if np.isfinite(v).any() else [None, None]
    joints = {n: dict({k: None if np.isnan(one[k][i]) else round(float(one[k][i]), 3) for k in one}, conf_ci=ci(np.array(raw["conf"])[:, i]), found_ci=ci(np.array(raw["found"])[:, i]), err_ci=ci(np.array(raw["err"])[:, i])) for i, n in enumerate(NAMES)}
    out = dict(counts, note=GROUPS[clip], used=len(lab), time_blocks=len(ids), joints=joints, control_joints=[NAMES[i] for i in ctl],
               largest_control_conf_gap=round(float(np.abs(one["conf"][ctl] - one["conf"][ctl].mean()).max()), 3),
               tested_less_control={k: dict(value=round(float(extra(one, k)), 3), ci=ci(np.array(boot[k]))) for k in boot})
    exact = dict(out, largest_control_conf_gap=float(np.abs(one["conf"][ctl] - one["conf"][ctl].mean()).max()),       # the rules are applied before rounding
                 tested_less_control={k: dict(value=float(extra(one, k)), ci=[float(x) for x in np.nanpercentile(boot[k], [2.5, 97.5])] if np.isfinite(boot[k]).any() else [None, None]) for k in boot})
    out["verdict"] = verdict(exact, joints[joint]); out["reading"] = reading(exact, joints[joint], models); return out


def missed_too_often(g):
    """plan.md: either model misses him in over 10 % of pictures."""
    return any(n > 0.1 * g["pictures"] for n in g["player_missed"].values())


def verdict(g, q):
    """The rules of plan.md, fixed before any result."""
    c, e = g["tested_less_control"]["conf"], g["tested_less_control"]["err"]
    if missed_too_often(g): return "inconclusive: a model misses the player in too many pictures"
    if q["conf_a"] < 0.7 or q["found_a"] < 0.9: return "inconclusive: model A does not find the joint reliably itself"
    if e["ci"][0] is not None and e["value"] >= 10 and e["ci"][0] > 5: return "taught a wrong place"
    if c["value"] >= 0.25 and c["ci"][0] > 0.10 and c["value"] > g["largest_control_conf_gap"]: return "taught absent"
    if -0.10 < c["ci"][0] and c["ci"][1] < 0.10: return "skipped"
    return "inconclusive: between the two"


def score(pair):
    joint = load(HERE / "manifest.json")["joint"]; res = {c: score_group(c, joint, pair) for c in GROUPS}
    for c in GROUPS: res[c].pop("reading")          # the note on C is for three()
    v = [res[c]["verdict"] for c in GROUPS]
    res["overall"] = v[0] if v[0] == v[1] or v[1].startswith("inconclusive") else "inconclusive: the two groups disagree"      # Ronaldo is the main group, Pulisic can only confirm or contradict
    dump((HERE if RUNS == HERE / "runs" else RUNS) / ("results_pair%d.json" % pair), res)
    for c in GROUPS:
        g = res[c]; print("\n%s (%s): %d pictures, %d used, %d time blocks, player missed %s" % (c, g["note"], g["pictures"], g["used"], g["time_blocks"], g["player_missed"]))
        print("%-15s %23s %23s %27s" % ("", "confidence A, B, A-B", "detected A, B, A-B", "error % height A, B, B-A"))
        for n, q in g["joints"].items(): print("%-15s" % (n + (" *" if n == joint else "")), *("%7s" % ("-" if q[k] is None else "%.2f" % q[k]) for k in ("conf_a", "conf_b", "conf", "found_a", "found_b", "found", "err_a", "err_b", "err")))
        print("tested joint less control:", json.dumps(g["tested_less_control"])); print("->", g["verdict"])
    print("\nOVERALL:", res["overall"])


def reading(g, q, models):
    """The note on set C in plan.md, fixed before C was trained. g compares two models: gap = first minus second, on the head, beyond the control joints.
    C gives no answer if it is under 0.7 confident of the head or misses him too often, whether it is the first or the second of the two.
    Without C (A against B) the first model is held to the main rules."""
    c, e = g["tested_less_control"]["conf"], g["tested_less_control"]["err"]
    if "c" in models: bad = q["conf_a" if models[0] == "c" else "conf_b"] < 0.7
    else: bad = q["conf_a"] < 0.7 or q["found_a"] < 0.9
    if bad or missed_too_often(g): return dict(confidence="no answer: a model is not usable", position="no answer")
    if c["value"] >= 0.25 and c["ci"][0] > 0.10 and c["value"] > g["largest_control_conf_gap"]: conf = "taught absent"
    elif c["ci"][0] > 0.10: conf = "harm, below the 0.25 limit"
    elif -0.10 < c["ci"][0] and c["ci"][1] < 0.10: conf = "alike"
    else: conf = "unclear"
    return dict(confidence=conf, position="worse" if e["value"] >= 10 and e["ci"][0] > 5 else "alike" if -5 < e["ci"][0] and e["ci"][1] < 5 else "unclear")


def three():
    """A, B and C of the second round, two at a time -> results_three.json."""
    joint = load(HERE / "manifest.json")["joint"]; res = {}
    for name, models in (("c_vs_b", ("c", "b")), ("a_vs_c", ("a", "c")), ("a_vs_b", ("a", "b"))):
        res[name] = {}
        for clip in GROUPS:
            g = score_group(clip, joint, 2, models); q = g["joints"][joint]; g.pop("verdict"); g["reading"] = g.pop("reading"); g["models"] = models; res[name][clip] = g
            print("%s %-8s head confidence %.2f, %.2f; gap beyond control %s; head error %.1f, %.1f; worse beyond control %s; missed %s -> %s" % (name, clip, q["conf_a"], q["conf_b"], json.dumps(g["tested_less_control"]["conf"]),
                  q["err_a"], q["err_b"], json.dumps(g["tested_less_control"]["err"]), g["player_missed"], g["reading"]))
    dump((HERE if RUNS == HERE / "runs" else RUNS) / "results_three.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["predict", "score", "three"]); ap.add_argument("--pair", type=int, choices=[1, 2], default=2); ap.add_argument("--go", action="store_true"); ap.add_argument("--set", choices=["ab", "c"], default="ab"); args = ap.parse_args()
    sys.exit(three() if args.step == "three" else predict(args.pair, args.go, tuple(args.set)) if args.step == "predict" else score(args.pair))
