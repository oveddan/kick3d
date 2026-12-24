"""Do the three added joints (neck, left toe, right toe) ever come apart from the joints they were copied from (nose, left eye, right eye)?
    .venv/bin/python -B twins.py e1        reads work/runs/<run>/last.ckpt   -> work/twins_<run>.json"""
from common import *
from e0_start import built


def main(run):
    small = run == "e1"; data = W / "data" / ("twenty" if small else "v2"); mod, mc, _ = built(data); ck = torch.load(W / "runs" / run / "last.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    start = {k: v.clone() for k, v in mod.model.state_dict().items()}; mod.load_state_dict(ck, strict=False); net = mod.model.to(DEVICE); now = mod.model.state_dict(); out = dict(run=run, tokens={}, places={})
    for k in ("transformer.decoder.keypoint_pos_embed", "transformer.keypoint_query_initializer.queries"):
        a = now[k].float().cpu(); out["tokens"][k] = dict(typical_size=round(float(a.norm(dim=1).median()), 3), typical_gap_between_other_joints=round(float(torch.pdist(a[:17]).median()), 3), gap_to_the_joint_it_was_copied_from={V2N[17 + i]: round(float((a[17 + i] - a[i]).norm()), 4) for i in range(3)}, moved_since_start={V2N[17 + i]: round(float((a[17 + i] - start[k][17 + i].cpu()).norm()), 4) for i in range(3)})
    P = pictures(data / "train", V2N); A = ask(net, mod.postprocess, images(P), V2N)
    for t, s in (("neck", "nose"), ("left_toe", "left_eye"), ("right_toe", "right_eye")):
        D = [(np.linalg.norm(g[1][t] - g[1][s]) / p["H"] * 100, np.linalg.norm(p["k"][t] - p["k"]["nose"]) / p["H"] * 100, np.linalg.norm(g[1][t] - p["k"][t]) / p["H"] * 100) for a, p in zip(A, P) for g in [pick(a, p["box"])] if g and t in p["k"] and "nose" in p["k"]]
        out["places"][t] = dict(n=len(D), copied_from=s, predicted_gap_to_it=round(float(np.median([d[0] for d in D])), 1), true_gap_to_the_head=round(float(np.median([d[1] for d in D])), 1), error=round(float(np.median([d[2] for d in D])), 1)) if D else None
    dump(W / f"twins_{run}.json", out); print(json.dumps(out, indent=1))


if __name__ == "__main__": main(sys.argv[1])
