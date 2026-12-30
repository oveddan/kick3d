"""Where each stored method puts his four foot points in the 36 pictures. Reads no hand mark and fits nothing. Writes predictions.json.
    uv run -q --with numpy --with scipy python handmarks/score/predict.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; HM = HERE.parent; ROOT = HM.parent
sys.dont_write_bytecode = True; sys.path.insert(0, str(ROOT / "baseline/sam3d"))
import common as C, compare as K, triangulate_n as T  # noqa: E402
FEET = ["right_ankle", "right_toe", "left_ankle", "left_toe"]; PUSH = 0.15
HEAD = ["head"] + [f"{s}_{j}" for j in ("shoulder", "elbow", "wrist", "hip", "knee") for s in ("right", "left")]
J = lambda p: json.loads((ROOT / p).read_text())
fit = {int(o): {n: np.array(x) for n, x in m["joints"].items()} for o, m in J("baseline/sam3d/fit_kick/body.json")["moments"].items()}
v1 = C.load_reference(); cams = C.load_views(); ents = {e["id"]: e for e in J("baseline/sam3d/out_kick/index.json")["entries"]}
tri = J("baseline/sam3d/tri_kick/body.json")["moments"]; rf = json.loads((HERE / "rfdetr.json").read_text())
tall = float(np.median([K.height_of(np.array([b[n] for n in C.OURS])) for o, b in fit.items() if o <= -20]))
def push(P, a=PUSH): return {n: P[n] + (a * (P[n] - P[n.replace("toe", "ankle")]) if "toe" in n else 0) for n in FEET}
out = dict(tall_m=tall, push=PUSH, pictures={})
for f in json.loads((HM / "frames.json").read_text())["frames"]:
    o, v = f["offset"], f["view"]; cam = cams[v][str(o)]["camera"]; B = fit[o]; z = C.cam_z(cam, C.hip_mid(B)); px = lambda P, N=FEET: {n: C.project(cam, P[n]).tolist() for n in N}
    e = ents[f["id"]]; m, why = K.read_person(json.loads((ROOT / "baseline/sam3d/out_kick/raw" / f"{e['id']}.json").read_text()), np.array(e["sent"], float) / 2, o); assert m, why
    (k2,), _ = C.map_model(m["names"], [m["kp2"]]); k2 = K.to_frame(k2, e); S = {n: k2[C.IDX[n]] for n in FEET}
    M = {"fit": px(B), "fit_pushed": px(push(B)), "v1": px(v1[o]) if o in v1 else {}, "v1_pushed": px(push(v1[o])) if o in v1 else {},
         "sam2d": {n: p.tolist() for n, p in S.items()}, "sam2d_pushed": {n: p.tolist() for n, p in push(S).items()}}
    r = rf[f["id"]]; ank = lambda p: {"left_ankle": p["kp"][15], "right_ankle": p["kp"][16]} if p else {}
    best = max([p for p in (r["upright"]["pick"], r["turned"]["pick"]) if p], key=lambda p: p["score"], default=None)
    M.update(rf_upright=ank(r["upright"]["pick"]), rf_turned=ank(r["turned"]["pick"]), rf_best=ank(best))
    out["pictures"][f["id"]] = dict(view=v, offset=o, phase=f["phase"], H_px=cam["focal"] * tall / z, cm_per_px=100 * z / cam["focal"], legs_renamed_by_pipeline=v in tri[str(o)]["lr_flipped_views"]["legs"],
        rf_score={k: (r[k]["pick"] or {}).get("score") for k in ("upright", "turned")}, methods=M, body=px(B, HEAD))
(HERE / "predictions.json").write_text(json.dumps(out, indent=1)); print("tall", tall, {k: (round(p["H_px"]), round(p["cm_per_px"], 2)) for k, p in out["pictures"].items()})
