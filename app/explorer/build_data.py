"""pipeline/workflow/.venv/bin/python app/explorer/build_data.py  -> app/explorer/data.json

Gathers what each step of the pipeline produced on the Pulisic video into one file for app/explorer/index.html.
Reads only stored results. Numbers and short text; no footage, no absolute paths.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("pipeline/step1/bench", "pipeline/pitchcam"):
    sys.path.insert(0, str(ROOT / p))
from score import match, tolerance_frames  # noqa: E402  the project's own way of counting a match
from template import soccer_penalty_area  # noqa: E402
sys.path.insert(0, str(ROOT / "experiments/body/baseline/sam3d"))
sys.modules.pop("common", None)            # pipeline/step1/bench has a common.py too
from common import OURS, SKEL, map_model  # noqa: E402

ID = "pulisic-bicycle-kick"
CONTACT = {"live": 273, "front": 2664, "side": 3206, "low": 3654, "goal": 3912, "close": 4361}
NAMES = {"live": "Live", "front": "Front replay", "side": "Side replay", "low": "Low replay", "goal": "In-goal replay", "close": "Close-up replay"}
CONTACT_KEY = {"P live": "live", "P front": "front", "P side": "side", "P low": "low", "P in-goal": "goal", "P close-up": "close"}


def load(rel):
    return json.loads((ROOT / rel).read_text())


def r(x, n=2):
    return np.round(np.asarray(x, float), n).tolist()


def pack(cam):
    """position 3, rotation by rows 9, focal, k1: the same 14 numbers as v2/overlay.json"""
    assert not cam.get("k2") and tuple(cam["size"]) == (1920, 1080)
    return r(cam["position"], 5) + r(np.ravel(cam["rotation"]), 9) + [round(cam["focal"], 4), round(cam["k1"], 7)]


def cuts():
    truth = load(f"pipeline/step1/testset/{ID}.json")
    tol, out = tolerance_frames(truth["fps"]), {}
    for name, d in (("ours", "ours"), ("transnet", "transnetv2")):
        pred = load(f"pipeline/step1/bench/pred/{d}/{ID}.json")
        m = match(truth["transitions"], pred, tol)
        out[name] = dict(found=[dict(f=p["first"], ok=j in m.values()) for j, p in enumerate(pred)],
                         missed=[(t["first"] + t["last"]) // 2 for i, t in enumerate(truth["transitions"]) if i not in m],
                         hit=[i in m for i in range(len(truth["transitions"]))])
    shots = []
    for s in truth["shots"]:
        view = next((v for v, f in CONTACT.items() if s["start"] <= f <= s["end"]), None)
        shots.append(dict(a=s["start"], b=s["end"], kind=s["kind"], view=view))
    return truth, shots, out


def picker():
    rows = []
    for s in sorted(load(f"pipeline/step1/pick/out/{ID}/shortlist.json")["ranked"], key=lambda s: s["n"]):
        m = next(iter(s["models"].values()))
        rows.append(dict(a=s["start"], b=s["end"], picked=s["in_shortlist"], says=m["verdict"]["reason"], sees=m["facts"]["description"]))
    return rows


def contacts():
    out = {}
    for s in load("experiments/contact/contact_frame/results.json")["shots"]:
        if s["shot"] in CONTACT_KEY:
            v = CONTACT_KEY[s["shot"]]
            assert s["hand"] == CONTACT[v]
            out[v] = dict(hand=s["hand"], within=s["target_frames"],
                          runs=[dict(f=x["frame"], ok=bool(x.get("within_target"))) for x in s["A_v2"]["runs"]])
    return out


def cameras():
    hand = {}
    for v, es in load("experiments/ball/ball_track/cameras.json")["views"].items():
        for e in es.values():
            t = e["real_offset"]
            t = float(round(t)) if abs(t - round(t)) <= 0.15 else round(t, 3)       # as in v2/make_overlay_data.py
            hand[e["frame"]] = dict(v=v, t=t, c=pack(e["camera"]), q=e["verdict"] if e["ok"] else "fail")
    auto = {}
    R = load("pipeline/autocam/results.json")
    for e in R["contact"] + R["other_frames"]:
        if e["clip"] != "pulisic":
            continue
        c = e["combined"]
        auto[e["frame"]] = dict(v=e["shot"], ok=c["accepted"], tuned=e["dev"] or f"pulisic/{e['shot']}" in R["dev_shots"])
        if c["accepted"]:
            auto[e["frame"]].update(c=pack(e[c["source"]]["camera"]), px=c["vs_hand"]["mean_px"])
    return hand, auto


def sam():
    out = {}
    for e in load("experiments/body/baseline/sam3d/out_kick/index.json")["entries"]:
        raw = load(f"experiments/body/baseline/sam3d/out_kick/raw/{e['id']}.json")
        md = raw["result"]["metadata"]
        assert len(md["people"]) == 1 and e["zoom"] == 1 and not e["full"]
        (xy,), _ = map_model(md["keypoint_names"], [np.array(md["people"][0]["keypoints_2d"], float)[:, :2]])
        assert np.isfinite(xy).all()
        out[e["frame"]] = r(xy + np.array(e["crop"][:2]), 1)
    return out


def rfdetr():
    out = {}
    for d in load("experiments/body/uncertainty/detections.json").values():
        p = d[d["picked"]]["pick"] if d["picked"] else None
        if not p:
            continue
        js = []
        for xy, S, c in list(zip(p["xy"], p["covariance"], p["confidence"]))[5:]:    # the 12 body joints; the face is left out
            w, U = np.linalg.eigh(np.array(S))                                      # full-frame pixels already, as in experiments/body/uncertainty/pictures.py
            js.append(r(xy, 1) + r(2 * np.sqrt(np.maximum(w[::-1], 0)), 2) + [round(float(np.arctan2(U[1, 1], U[0, 1])), 4), round(c, 3)])
        out[d["frame"]] = js
    return out


def hand_marks():
    out = {}
    for f in sorted((ROOT / "handmarks/marks").glob("*.json")):
        m = json.loads(f.read_text())
        pts = [[q["x"], q["y"], n] for n, q in m["blind"]["marks"].items() if q["status"] == "placed" and n.endswith(("ankle", "toe"))]
        if pts:
            out[m["video_frame"]] = pts
    return out


def main():
    truth, shots, det = cuts()
    hand, auto = cameras()
    body = load("v2/pulisic.json")
    assert body["joints"] == OURS
    T = soccer_penalty_area()
    pitch = [np.linspace(a, b, max(2, int(np.linalg.norm(np.subtract(b, a))) + 1)) for a, b in T.lines.values()] + [T.curves["arc"][::6]]
    data = dict(fps=truth["fps"], frames=truth["frame_count"], names=NAMES, contact=CONTACT,
                transitions=[dict(type=t["type"], a=t["first"], b=t["last"]) for t in truth["transitions"]],
                shots=shots, cuts=det, picker=picker(), finder=contacts(), hand=hand, auto=auto, sam=sam(), rf=rfdetr(), marks=hand_marks(),
                joints=OURS, bones=[[OURS.index(a), OURS.index(b)] for a, b in SKEL], pitch=[r(p) for p in pitch],
                body={k: dict(t=body[k]["t"], xyz=r(body[k]["xyz"], 5)) for k in ("hand", "auto")},
                ball=dict(t=body["ball"]["t"], xyz=r(body["ball"]["xyz"], 4)))
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    assert "/Users/" not in text
    (HERE / "data.json").write_text(text)
    print(len(text) // 1024, "KB;", {k: len(data[k]) for k in ("shots", "picker", "hand", "auto", "sam", "rf", "marks")})
    for k, v in det.items():
        print(k, sum(v["hit"]), "of", len(v["hit"]), "found; false:", [x["f"] for x in v["found"] if not x["ok"]], "missed:", v["missed"])


if __name__ == "__main__":
    main()
