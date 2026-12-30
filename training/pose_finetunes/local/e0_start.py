"""E0. What a fine-tune starts from: which stock weights load into a 20-joint (v2) or 16-joint (v1) model, and does that model still place joints
before any training step?   .venv/bin/python -B e0_start.py   -> work/e0.json"""
import hashlib, logging
from common import *
import rfdetr; from importlib.metadata import version
from rfdetr import RFDETRKeypointPreview
from rfdetr.training import RFDETRModelModule


def built(data):
    """The network exactly as RFDETR.train() builds it for this dataset, up to the first step."""
    m = RFDETRKeypointPreview(pretrain_weights=str(CKPT), device="cpu"); c = m.get_train_config(dataset_dir=str(data), output_dir=str(W / "e0"), tensorboard=False)
    m._align_keypoint_schema_from_dataset(c); m._align_num_classes_from_dataset(str(data)); mod = RFDETRModelModule(m.model_config, c); return mod, m.model_config, c


def compare(net, ck):
    now = net.state_dict(); r = dict(tensors_in_checkpoint=len(ck), tensors_in_model=len(now), missing_from_checkpoint=sorted(set(now) - set(ck)), unused_from_checkpoint=sorted(set(ck) - set(now)), identical=0, resized={}, same_shape_but_changed={})
    for k in now:
        if k not in ck: continue
        a, b = ck[k].cpu().float(), now[k].cpu().float()
        if a.shape != b.shape:
            n = min(len(a), len(b)); r["resized"][k] = dict(checkpoint=list(a.shape), model=list(b.shape), first_rows_equal=bool(a.dim() == b.dim() and a.shape[1:] == b.shape[1:] and torch.equal(a[:n], b[:n])),
                extra_rows_copy_rows=[next((j for j in range(len(a)) if torch.equal(a[j], b[i])), None) for i in range(len(a), len(b))] if a.shape[1:] == b.shape[1:] else None)
        elif torch.equal(a, b): r["identical"] += 1
        else: r["same_shape_but_changed"][k] = dict(shape=list(a.shape), rows_changed=[i for i in range(len(a)) if not torch.equal(a[i], b[i])][:12])
    return r


def main():
    out = dict(rfdetr=version("rfdetr"), torch=torch.__version__, device=DEVICE, checkpoint=CKPT.name, sha256=hashlib.sha256(CKPT.read_bytes()).hexdigest()); pics = front(); ims = images(pics)
    raw = torch.load(CKPT, map_location="cpu", weights_only=False); ck = raw["model"]; stock = RFDETRKeypointPreview(pretrain_weights=str(CKPT), device=DEVICE)
    kept = [load(V1 / "work/answers/stock/front" / (p["path"].stem + ".json")) for p in pics]; out["hosted_stock"] = score(kept, pics)
    local = ask(stock.model.model, stock.model.postprocess, ims, COCO); out["local_stock"] = score(local, pics); dump(W / "answers/stock_local/front.json", local)
    def gap(a, b):
        d = [np.linalg.norm(x[1][n] - y[1][n]) / p["H"] * 100 for q, r, p in zip(a, b, pics) for x, y in [(pick(q, p["box"]), pick(r, p["box"]))] if x and y for n in COCO if n in x[1] and n in y[1]]
        return dict(n=len(d), median=round(float(np.median(d)), 2), p90=round(float(np.percentile(d, 90)), 2), over10=int(np.sum(np.array(d) > 10)))
    out["local_stock_against_hosted_stock_pct_height"] = gap(local, kept)
    for nm, data, names in (("v2_20_joints", dataset("v2"), V2N), ("v1_16_joints", dataset("v1", V1 / "work/data"), V1N)):
        mod, mc, tc = built(data); r = compare(mod.model, ck); r["schema"] = mc.num_keypoints_per_class; r["flip_pairs"] = tc.keypoint_flip_pairs
        a = ask(mod.model.to(DEVICE), mod.postprocess, ims, names); r["B_before_any_step"] = score(a, pics)
        if nm[1] == "2": r["joints_0_16_against_local_stock_pct_height"] = gap(a, local)
        else: r["by_slot_against_local_stock_pct_height"] = gap([dict(predictions=[dict(p, keypoints=[dict(q, **{"class": COCO[i]}) for i, q in enumerate(p["keypoints"])]) for p in x["predictions"]]) for x in a], local)
        r["each_joint_starts_as"] = {n: COCO[i % 17] for i, n in enumerate(names)}; out[nm] = r
    dump(W / "e0.json", out); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()
