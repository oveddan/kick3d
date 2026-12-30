"""The Roboflow side: v2's own steps on this folder's data. Each step runs once; state in work/state.json, the training request in work/start.json.
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v5/rf.py upload | addtest | generate | verify | train [checkpoint] | epochs [min | done] [seconds]"""
import importlib.util as U, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; V2 = HERE.parents[2] / "training/pose_finetunes/v2"; NAME = "kick-pose-v5"; CK = "3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t1"; LOG = HERE / "work/start.json"
sys.path.insert(0, str(HERE)); from build import NAMES as N20, SPLITS       # noqa: E402
sys.modules.pop("build")
spec = U.spec_from_file_location("v2_rf", V2 / "rf.py"); R = U.module_from_spec(spec); spec.loader.exec_module(R)
assert N20 == R.NAMES, "not v2's joints and order"
R.HERE, R.DATA, R.STATE, R.NAME, R.SPLITS = HERE, HERE / "work/data", HERE / "work/state.json", NAME, SPLITS


def local():
    m = R.load(HERE / "manifest.json"); held = m["held_out_check"]
    for s in SPLITS:
        f = R.DATA / s / "_annotations.coco.json"
        if R.sha(f) != m["annotations_sha256"][s] or sorted(p.name for p in (R.DATA / s).glob("*.jpg")) != m["files"][s]: R.stop(s + " is not what build.py made")
    test = {p["id"] + ".jpg" for p in R.load(HERE.parents[2] / "training/labels/pictures.json")["pictures"] if p["split"] != "train"}; mine = {f.removeprefix("copy_") for s in SPLITS for f in m["files"][s]}
    if mine & test or {d + ".jpg" for d in held["dropped"]} & mine or any(f.startswith(("yamal", "pulisic_front")) for f in mine): R.stop("a held-out picture is in the upload")
    return m


R.local = local


def addtest(rfapi, key, ws, st):
    """The first upload had no test split and Roboflow refused to train (work/start.json). Adds the two copies, then a new version."""
    import shutil, tempfile
    local()
    if st.get("uploaded") != 321 or st.get("test_added"): R.stop("not the state this step is for")
    with tempfile.TemporaryDirectory(prefix="kick-pose-") as tmp:
        shutil.copytree(R.DATA / "test", Path(tmp) / "test"); a = ws.upload_dataset(tmp, st["project"], project_license="Private", project_type="keypoint-detection", use_zip_upload=True, annotation_overwrite=False, batch_name=NAME + "-test", tags=[NAME])
    r = a.get("result") or {}; print(r)
    if a.get("status") != "completed" or r.get("duplicates") or r.get("uploaded") != 2 or r.get("annotated") != 2: R.stop("the two pictures were not taken")
    R.remember(st, test_added=2, uploaded=323, first_version=st["version"], version=None, verified=None)


def train(rfapi, key, ws, st):
    import requests
    if not (st.get("verified") or {}).get("ok"): R.stop("verify first")
    ck = (sys.argv + [CK])[2]; log = R.load(LOG) if LOG.exists() else []; where = key, ws.url, st["project"], st["version"]
    if any(x["status"] < 300 or x["status"] >= 500 or (x["body"]["checkpoint"] == ck and "insufficient_split_images" not in str(x["answer"])) for x in log): R.stop("already started, unclear, or this checkpoint was already asked")
    if [t for t in rfapi.list_trainings_for_version(*where) if (t.get("trainingId") or t.get("id")) not in st.get("known", [])]: R.stop("there is a training already")
    r = rfapi.get_train_recipe(*where, model_type=R.TYPE)["template"]; r["hyperparameters"] = dict(r.get("hyperparameters") or {}, early_stopping=False, epochs=R.EPOCHS)
    bare = lambda q: {k: v for k, v in q.items() if k not in ("source_version", "input")}; old = R.load(V2 / "run.json")["recipe"]; print("input:", r["input"], "baked:", {k: v for k, v in r["source_version"].items() if not k.endswith("_id")})
    same = lambda a, b, k: a[k] == b[k]
    if bare(old) != bare(r) or dict(old["input"], splits=0) != dict(r["input"], splits=0) or not all(same(old["source_version"], r["source_version"], k) for k in ("baked_preprocessing", "baked_augmentation", "assertions")): R.stop("the recipe is not v2's: %s" % r)
    path = "/3d-sports/%s/%s/v2/trainings" % (st["project"], st["version"]); body = dict(modelType=R.TYPE, checkpoint=ck, epochs=R.EPOCHS, trainRecipe=r)
    a = requests.post(rfapi.API_URL + path, params=dict(api_key=key), json=body, timeout=300); ans = a.json() if "json" in a.headers.get("content-type", "") else a.text[:2000]
    log.append(dict(at=R.now(), method="POST", path=path, body=body, status=a.status_code, answer=ans)); R.dump(LOG, log); print(a.status_code, str(ans)[:1200])
    if a.status_code < 300: R.remember(st, trainings=[dict(id=ans["trainingId"], started=R.now())])


def epochs(rfapi, key, ws, st):
    import requests
    want, end = sys.argv[2], time.time() + int(sys.argv[3]); i = st["trainings"][0]["id"]
    while True:
        try:
            r = requests.get("%s/%s/%s/%s/v2/trainings/get" % (rfapi.API_URL, ws.url, st["project"], st["version"]), params=dict(api_key=key, trainingId=i, includeEpochs="true"), timeout=120); r.raise_for_status(); d = r.json(); R.dump(HERE / "epochs.json", d)
            n = len(d.get("epochs") or []); print(time.strftime("%H:%M:%S"), d["status"], n, d.get("exception"), flush=True)
            if d["status"] in ("finished", "failed", "stopped", "cancelled") or (want != "done" and n >= int(want)): break
        except Exception as e: print(time.strftime("%H:%M:%S"), "retrying after", type(e).__name__, str(e)[:100], flush=True)
        if time.time() > end: break
        time.sleep(60)


if __name__ == "__main__":
    st = R.load(R.STATE) if R.STATE.exists() else {}; roboflow, rfapi, key = R.sdk(); ws = roboflow.Roboflow(api_key=key).workspace()
    if ws.url != "3d-sports" or st.get("project", NAME) != NAME: R.stop("wrong workspace or project")
    dict(upload=R.upload, addtest=addtest, generate=R.generate, verify=R.verify, train=train, epochs=epochs)[sys.argv[1]](rfapi, key, ws, st)
