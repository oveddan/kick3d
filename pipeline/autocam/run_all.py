"""Run both approaches on every test frame. uv run python pipeline/autocam/run_all.py OUT.json [contact|dev|all]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from shots import HERE, frame, hand
import assign as A, learned_solve as B
from evaluate import compare
from judge import judge
from common import cam_json, feature_rms
DEV = {("pulisic", "side"), ("ronaldo", "live"), ("pulisic", "front"), ("ronaldo", "side_slow")}


def pack(r, h, t):
    j = judge(r); o = dict(solved=r is not None, accepted=j["accepted"], check=j, seconds=round(t))
    if r is None: return o
    o.update(vs_hand=compare(r["cam"], h), camera=cam_json(r["cam"]), stage=r["stage"], score={k: None if v is None else round(v, 3) for k, v in r["check"].items()}, runner_up=round(r["second"], 3), on_paint_px={n: round(v, 2) for n, v in r["per"].items()},
             hand_on_same_paint_px={n: round(min(feature_rms(h, n, p), 999), 2) for n, p in r["feats"].items()}, feats={n: np.round(p, 2).tolist() for n, p in r["feats"].items()})
    return o


def one(e):
    A.ERRORS.clear(); im = frame(e["clip"], e["frame"]); h, v = hand(e["clip"], e["shot"], e["off"]); ev = A.Evidence(im); k = f"{e['clip']}_{e['frame']}"; o = dict(e, dev=(e["clip"], e["shot"]) in DEV and e["contact"])
    o["hand_score"] = {k: None if v is None else round(v, 3) for k, v in A.score(ev, h, 4.0).items()}; t = time.time()
    try: r, _ = A.classical(im, ev)
    except Exception as x: r = None; o["classical_error"] = repr(x)
    o["classical"] = pack(r, h, time.time() - t)
    for W in ("SV", "MV"):
        if W == "SV" and not e["contact"]: continue          # the single-view weights are only compared on contact frames
        t = time.time()
        try: raw, solved, r = B.solve(ev, B.REC[W][k])
        except Exception as x: raw = solved = r = None; o[W + "_error"] = repr(x)
        o["learned_" + W] = pack(r, h, time.time() - t)
        for key, c in (("network_only_", raw), ("network_plus_solver_", solved)): o[key + W] = dict(solved=c is not None, vs_hand=c and compare(c, h))
    o["errors"] = dict(A.ERRORS)
    return o


if __name__ == "__main__":
    L = json.loads((HERE / "work/frames.json").read_text()); w = sys.argv[2]
    L = [e for e in L if w == "all" or e["contact"] and (w == "contact" or (e["clip"], e["shot"]) in DEV)]; R = []
    with ProcessPoolExecutor(12) as p:
        for f in as_completed([p.submit(one, e) for e in L]):
            r = f.result(); R.append(r); (HERE / "work" / sys.argv[1]).write_text(json.dumps(R))
            print(r["clip"], r["shot"], r["off"], *[(m, r[m]["accepted"], r[m].get("vs_hand", {}).get("mean_px"), r[m]["check"].get("why"), r[m]["check"].get("loo_median_px"), r[m]["check"].get("sd_rel")) for m in ("classical", "learned_SV", "learned_MV") if m in r], [v for k, v in r.items() if k.endswith(("error", "errors")) and v], flush=True)
