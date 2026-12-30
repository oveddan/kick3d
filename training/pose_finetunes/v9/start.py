"""Our own starting weights for 19 joints, the twin of training/pose_finetunes/v8/start.py, taken from the stock pose weights joint by joint; each toe starts as its ankle. Inference only on the laptop.
    training/pose_finetunes/local/.venv/bin/python -B training/pose_finetunes/v9/start.py pack          -> work/start/{weights.pt,class_names.txt,roboflow_deploy.zip}, work/local_check.json
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v9/start.py upload | check [minutes]     (after `rf.py G upload, generate, verify`) version 2, the upload, hosted against laptop"""
import json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; UP = H / "work/start"; MODEL = "3d-sports/kick-pose-v9-2-rfdetr-keypoint-preview-t1"; what = sys.argv[1]
PICS = ["seriea_5_", "yfb_9_", "rnvd_3_", "rnvd_7_", "pulisic_side_"]      # one training picture from each of these shots, the middle one
names = lambda: [L[len(L) // 2] for s in PICS for L in [sorted(p.name for p in (H / "work/data/train").glob(s + "*.jpg"))]]

if what == "pack":
    sys.path.insert(0, str(ROOT / "training/pose_finetunes/local")); from common import *      # noqa: F403
    H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); from copy import copy
    from build import NAMES
    from rfdetr import RFDETRKeypointPreview
    from roboflow.util.model_processor import package_custom_weights_interactive as pk
    stock = torch.load(CKPT, map_location="cpu", weights_only=False)["model"]; FROM = [COCO.index(n.replace("toe", "ankle")) for n in NAMES]; print(list(zip(NAMES, [COCO[i] for i in FROM])))
    m = RFDETRKeypointPreview(pretrain_weights=str(CKPT), num_keypoints_per_class=[0, 19], num_classes=1, device="cpu"); sd = m.model.model.state_dict(); ROWS = [n for n in sd if sd[n].shape != stock[n].shape and "mask" not in n]; print("tensors with a row per joint:", ROWS); assert len(ROWS) == 3
    with torch.no_grad():
        for n in ROWS: assert sd[n].shape == (19, 256); sd[n].copy_(stock[n][FROM])
    assert all(torch.equal(sd[n], stock[n]) for n in sd if n not in ROWS and "mask" not in n and sd[n].shape == stock[n].shape), "something else differs from stock"
    m.model.class_names = ["player"]; b = m.model.args = copy(m.model.args); b.num_keypoints_per_class = [0, 19]; b.class_names = ["player"]; b.num_classes = m.model_config.num_classes; b.pretrain_weights = CKPT.name
    UP.mkdir(parents=True, exist_ok=True); m.export_for_roboflow(UP); print(pk("rfdetr-keypoint-preview", str(UP), "weights.pt", build_dir=str(UP)).archive_path.name)
    k = torch.load(UP / "weights.pt", map_location="cpu", weights_only=False); a = vars(k["args"]) if not isinstance(k["args"], dict) else k["args"]; assert not [q for q, v in a.items() if "/Users" in str(v)], "a path of this machine is in the file"
    assert all(torch.equal(k["model"][n], stock[n][FROM]) for n in ROWS); print({q: a.get(q) for q in ("num_keypoints_per_class", "num_classes", "class_names")}, (UP / "class_names.txt").read_text().split())
    r = RFDETRKeypointPreview(pretrain_weights=str(UP / "weights.pt"), num_keypoints_per_class=[0, 19], num_classes=1, device="cpu"); s = RFDETRKeypointPreview(pretrain_weights=str(CKPT), device="cpu"); T = [Image.open(H / "work/data/train" / n) for n in names()]
    dump(H / "work/local_check.json", dict(names=names(), ours=ask(r.model.model, r.model.postprocess, T, NAMES), stock=ask(s.model.model, s.model.postprocess, T, COCO))); raise SystemExit

sys.path.insert(0, str(ROOT / "training/exp_unlabelled")); from shared import dump, load, sdk      # noqa: E402
if what == "upload":
    import importlib.util as U, requests
    argv, sys.argv = sys.argv, ["rf.py", "G", "none"]; spec = U.spec_from_file_location("v6_rf", ROOT / "training/pose_finetunes/v6/rf.py"); X = U.module_from_spec(spec); spec.loader.exec_module(X); R = X.R; R.STATE = H / "work/version2.json"; st = load(R.STATE) if R.STATE.exists() else {}
    roboflow, rfapi, key = sdk(); ws = roboflow.Roboflow(api_key=key).workspace()
    if ws.url != "3d-sports" or st.get("upload"): R.stop("wrong workspace, or already asked")
    if not st.get("project"): R.remember(st, project="kick-pose-v9")
    R.generate(rfapi, key, ws, st)
    if st["version"] != "2": R.stop("version %s, not 2" % st["version"])
    R.verify(rfapi, key, ws, st); path = "/3d-sports/kick-pose-v9/2/uploadModel"; q = dict(modelType=R.TYPE, nocache="true"); r = requests.get(rfapi.API_URL + path, params=dict(q, api_key=key), timeout=120); log = dict(at=R.now(), method="GET", path=path, query=q, status=r.status_code)
    if r.status_code != 200: R.remember(st, upload=dict(log, answer=r.text[:2000])); R.stop("%d %s" % (r.status_code, r.text[:500]))
    with open(UP / "roboflow_deploy.zip", "rb") as f: p = requests.put(r.json()["url"], data=f, timeout=1800)
    R.remember(st, upload=dict(log, put_status=p.status_code, put_at=R.now())); print(st["upload"])
if what in ("check", "local"):
    import numpy as np
    d = load(H / "work/local_check.json"); C = load(H / "work/data/train/_annotations.coco.json"); im = {i["file_name"]: i["id"] for i in C["images"]}; an = {a["image_id"]: a for a in C["annotations"]}; Q = {q["id"]: q for q in load(ROOT / "training/labels/proposals.json")["pictures"]}; P = {p["id"]: p for p in load(ROOT / "training/labels/pictures.json")["pictures"]}
    if what == "check":
        _, rfapi, key = sdk(); import requests; from roboflow.config import SERVERLESS_URL
        end = time.time() + 60 * float((sys.argv + ["20"])[2]); d["hosted"] = []
        for n in d["names"]:
            while True:
                try: r = requests.post("%s/%s" % (SERVERLESS_URL, MODEL), params=dict(api_key=key, confidence=5, keypoint_confidence=0), files={"file": ("a.jpg", (H / "work/data/train" / n).read_bytes(), "image/jpeg")}, timeout=300); c, t = r.status_code, r.text[:200]
                except Exception as e: c, t = 0, type(e).__name__
                if c == 200: break
                print(time.strftime("%H:%M:%S"), c, t, flush=True)
                if time.time() > end or "keyhelper" in t: raise SystemExit("STOP: no hosted answer")
                time.sleep(45)
            d["hosted"].append(r.json())
    def iou(a, b): i = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)
    def his(a, n):
        x, y, w, h = an[im[n]]["bbox"]; c = [p for p in a["predictions"] if iou([p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2], [x, y, x + w, y + h]) >= .3]; p = max(c, key=lambda p: p["confidence"]); return {k["class"]: np.array([k["x"], k["y"]]) for k in p["keypoints"]}
    G = {k: [his(a, n) for a, n in zip(d[k], d["names"])] for k in d if k != "names"}; HT = [Q[n[:-4]]["tall"] * P[n[:-4]]["scale"] for n in d["names"]]; out = {}
    dist = lambda a, b, js, to=lambda j: j: [100 * float(np.linalg.norm(x[j] - y[to(j)])) / h for x, y, h in zip(G[a], G[b], HT) for j in js if j in x and to(j) in y]; J17 = [j for j in G["ours"][0] if "toe" not in j]; assert len(J17) == 17
    main = "hosted" if what == "check" else "ours"; tests = {"our 17 against stock on the laptop": dist(main, "stock", J17), "toe against its own ankle": dist(main, main, ("left_toe", "right_toe"), lambda j: j.replace("toe", "ankle"))}
    if what == "check": tests["hosted against laptop, 19 joints"] = dist("hosted", "ours", list(G["ours"][0]))
    for k, e in tests.items(): out[k] = dict(n=len(e), median=round(float(np.median(e)), 2), p90=round(float(np.percentile(e, 90)), 2), max=round(max(e), 2)); print(k, out[k])
    ok = all(v["median"] <= 2 for v in out.values()); dump(H / ("work/%s_result.json" % what), dict(ok=ok, pictures=d["names"], **out)); print("PASS" if ok else "FAIL")
