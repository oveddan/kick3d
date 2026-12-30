"""One more upload: our weights in the stock layout (an empty background slot, then the person with 20 joints), tied to version 4 (identical to version 1).
    layout.py pack      (training/pose_finetunes/local's python) the SDK's own packing, and the local answers on the 5 check pictures
    layout.py upload    a new version, checked, then the upload
    layout.py watch [minutes]    training record and hosted inference every 60 s; survives network errors"""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; UPB = H / "work/upload_bg"; MODEL = "kick-pose-v2-4-rfdetr-keypoint-preview-t1"; LOG = H / "work/v4_watch.json"
what = sys.argv[1]
if what == "pack":
    sys.path.insert(0, str(H.parents[2] / "training/pose_finetunes/local"))
    from common import *                                  # noqa: F403
    from rfdetr import RFDETRKeypointPreview
    from roboflow.util.model_processor import package_custom_weights_interactive as pk
    b = pk("rfdetr-keypoint-preview", str(UPB), "weights.pt", build_dir=str(UPB)); print(b)
    a = vars(torch.load(UPB / "weights.pt", map_location="cpu", weights_only=False)["args"]); print({k: a.get(k) for k in ("num_keypoints_per_class", "num_classes", "class_names", "resolution", "pretrain_weights", "dataset_dir", "output_dir")}, "class file:", (UPB / "class_names.txt").read_text().split())
    assert not [k for k, v in a.items() if "/Users" in str(v)]
    r = RFDETRKeypointPreview(pretrain_weights=str(UPB / "weights.pt"), num_keypoints_per_class=[0, 20], num_classes=1, device="cpu"); old = load(H / "work/local_check.json"); T = V2 / "work/data/train"
    dump(H / "work/local_check_v4.json", [dict(o, answer=q) for o, q in zip(old, ask(r.model.model, r.model.postprocess, [Image.open(T / o["name"]) for o in old], V2N))]); raise SystemExit
import version2 as V                                      # noqa: E402
from version2 import dump, load, rf, sdk, stop            # noqa: E402
if what == "upload":
    import requests
    roboflow, rfapi, key = sdk(); ws = roboflow.Roboflow(api_key=key).workspace(); rf.STATE = H / "work/version4.json"; st = load(rf.STATE) if rf.STATE.exists() else {}
    if ws.url != "3d-sports" or st.get("upload"): stop("wrong workspace, or already asked")
    V.generate(rfapi, key, ws, st)
    if st["version"] != "4": stop("version %s, not 4" % st["version"])
    path = "/3d-sports/kick-pose-v2/4/uploadModel"; q = dict(modelType=V.TYPE, nocache="true"); r = requests.get(rfapi.API_URL + path, params=dict(q, api_key=key), timeout=120); log = dict(at=rf.now(), method="GET", path=path, query=q, status=r.status_code)
    if r.status_code != 200: rf.remember(st, upload=dict(log, answer=r.text[:2000])); stop("%d %s" % (r.status_code, r.text[:500]))
    with open(UPB / "roboflow_deploy.zip", "rb") as f: p = requests.put(r.json()["url"], data=f, timeout=1800)
    rf.remember(st, upload=dict(log, put_status=p.status_code, put_at=rf.now())); print(st["upload"])
if what == "watch":
    _, rfapi, key = sdk(); import requests; from roboflow.config import SERVERLESS_URL
    end = time.time() + 60 * float((sys.argv + ["15"])[2]); pic = (H.parents[2] / "training/pose_finetunes/v2/work/data/train" / load(H / "work/local_check.json")[0]["name"]).read_bytes(); log = []
    while True:
        try:
            r = requests.get(rfapi.API_URL + "/3d-sports/kick-pose-v2/4/v2/trainings", params=dict(api_key=key), timeout=120); r.raise_for_status(); t = r.json()["trainings"]; d = {}
            if t: d = requests.get(rfapi.API_URL + "/3d-sports/kick-pose-v2/4/v2/trainings/get", params=dict(api_key=key, trainingId=t[-1]["id"]), timeout=120).json(); d.pop("trainRecipe", None)
            i = requests.post("%s/3d-sports/%s" % (SERVERLESS_URL, MODEL), params=dict(api_key=key, confidence=5, keypoint_confidence=0), files={"file": ("a.jpg", pic, "image/jpeg")}, timeout=300)
            log.append(dict(at=rf.now(), record=d, http=i.status_code, answer=i.text[:200])); dump(LOG, log); print(rf.now(), d.get("trainingId"), d.get("status"), d.get("exception"), i.status_code, flush=True)
            if i.status_code == 200 or d.get("status") == "failed": break
        except Exception as e: print(rf.now(), "retrying after", type(e).__name__, str(e)[:120], flush=True)
        if time.time() > end: break
        time.sleep(60)
