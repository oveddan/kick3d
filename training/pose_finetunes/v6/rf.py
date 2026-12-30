"""The Roboflow side of runs A to G. D trains on C's uploaded version and E on v5's, so they only have `train` and `watch`. Each step runs once; state in <folder>/work/state.json, the training request in <folder>/work/start.json.
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v6/rf.py A|B|C|D|E|F|G upload | generate | verify | train | watch [hours]"""
import importlib.util as U, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; V2 = ROOT / "training/pose_finetunes/v2"; CK = "3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t1"
sys.path.insert(0, str(HERE)); from build import N17, N20, RUNS, SPLITS       # noqa: E402
SHARE = dict(D=("training/pose_finetunes/v7_onestage", "kick-pose-v7", "training/pose_finetunes/v7"), E=("training/pose_finetunes/v5_repeat", "kick-pose-v5", "training/pose_finetunes/v5"))      # folder, project, whose uploaded version
sys.modules.pop("build"); RUNS = dict(RUNS, F=("training/pose_finetunes/v8", "kick-pose-v8"), G=("training/pose_finetunes/v9", "kick-pose-v9"), **SHARE); RUN, STEP = sys.argv[1:3]; FOLDER, NAME = ROOT / RUNS[RUN][0], RUNS[RUN][1]; LOG = FOLDER / "work/start.json"
spec = U.spec_from_file_location("v2_rf", V2 / "rf.py"); R = U.module_from_spec(spec); spec.loader.exec_module(R)
R.HERE, R.DATA, R.STATE, R.NAME, R.SPLITS, R.NAMES = FOLDER, FOLDER / "work/data", FOLDER / "work/state.json", NAME, SPLITS, N17 if RUN in "CD" else N20
if RUN == "G": R.NAMES = N17 + ["left_toe", "right_toe"]; CK = "3d-sports/kick-pose-v9-2-rfdetr-keypoint-preview-t1"
if RUN == "F": R.NAMES = ["nose"] + N17[5:] + ["left_toe", "right_toe"]; CK = "3d-sports/kick-pose-v8-2-rfdetr-keypoint-preview-t1"
POSE = {"modelType": "rfdetr-keypoint-two-stage", "stages": {"detector": {"modelType": "rfdetr-small"}, "keypointHead": {"modelType": "rfpose-medium"}}}; END = ("finished", "failed", "stopped", "cancelled", "canceled", "error")


def local():
    m = R.load(FOLDER / "manifest.json"); v5 = R.load(ROOT / "training/pose_finetunes/v5/manifest.json")
    for s in SPLITS:
        if R.sha(R.DATA / s / "_annotations.coco.json") != m["annotations_sha256"][s] or sorted(p.name for p in (R.DATA / s).glob("*.jpg")) != m["files"][s] or m["files"][s] != v5["files"][s]: R.stop(s + " is not what build.py made, or not v5's pictures")
    bad = {p["id"] + ".jpg" for p in R.load(ROOT / "training/labels/pictures.json")["pictures"] if p["split"] != "train"}
    if {f.removeprefix("copy_") for s in SPLITS for f in m["files"][s]} & bad or any(f.startswith(("yamal", "pulisic_front")) for s in SPLITS for f in m["files"][s]): R.stop("a held-out picture is in the upload")
    return m


R.local = local


def train(rfapi, key, ws, st):
    import requests
    if not (st.get("verified") or {}).get("ok"): R.stop("verify first")
    where = key, ws.url, st["project"], st["version"]
    there = {t.get("trainingId") or t.get("id") for t in rfapi.list_trainings_for_version(*where)}
    if LOG.exists() or there - set(st.get("known", [])): R.stop("already asked, or there is a training already: %s" % there)
    if not (FOLDER / "plan.md").read_text().strip(): R.stop("no plan on disk")
    if RUN in "FG" and not R.load(FOLDER / "work/check_result.json")["ok"]: R.stop("the starting weights did not pass their check")
    if RUN == "C": body = POSE
    elif RUN == "E": body = R.load(ROOT / "training/pose_finetunes/v5/run.json")["requests"][-1]["body"]
    else:
        r = rfapi.get_train_recipe(*where, model_type=R.TYPE)["template"]; r["hyperparameters"] = dict(r.get("hyperparameters") or {}, early_stopping=False, epochs=R.EPOCHS); old = R.load(ROOT / "training/pose_finetunes/v5/run.json")["requests"][-1]["body"]["trainRecipe"]
        bare = lambda q: dict(q, source_version={k: v for k, v in q["source_version"].items() if not k.endswith("_id")})
        if bare(old) != bare(r): R.stop("the recipe is not v5's: %s" % r)
        body = dict(modelType=R.TYPE, checkpoint=CK, epochs=R.EPOCHS, trainRecipe=r)
        if RUN == "D": del body["checkpoint"]
    path = "/3d-sports/%s/%s/v2/trainings" % (st["project"], st["version"]); a = requests.post(rfapi.API_URL + path, params=dict(api_key=key), json=body, timeout=300); ans = a.json() if "json" in a.headers.get("content-type", "") else a.text[:2000]
    R.dump(LOG, dict(at=R.now(), method="POST", path=path, body=body, status=a.status_code, answer=ans)); print(a.status_code, str(ans)[:900])
    if a.status_code >= 300: R.stop("refused")
    R.remember(st, trainings=[dict(id=ans["trainingId"], started=R.now())])


def watch(rfapi, key, ws, st):
    """Until the training has ended. Every error is waited out, so a sleeping laptop does no harm."""
    import requests
    base = "%s/3d-sports/%s/%s/v2/trainings" % (rfapi.API_URL, st["project"], st["version"]); top = st["trainings"][0]["id"]; end, last = time.time() + 3600 * float((sys.argv + ["12"])[3]), None
    while time.time() < end:
        try:
            get = lambda i: (lambda r: (r.raise_for_status(), r.json())[1])(requests.get(base + "/get", params=dict(api_key=key, trainingId=i, includeEpochs="true"), timeout=120)); d = get(top)
            if RUN == "C":
                l = requests.get(base, params=dict(api_key=key), timeout=120); l.raise_for_status(); d = dict(parent=d, listed=l.json()["trainings"]); d["stages"] = {t["id"]: get(t["id"]) for t in d["listed"] if t["id"] != top}
            R.dump(FOLDER / "epochs.json", d); p = d.get("parent", d); line = p["status"], len(p.get("epochs") or []), str(p.get("exception"))[:300], [(v.get("modelType"), v.get("status"), len(v.get("epochs") or [])) for v in d.get("stages", {}).values()]
            if line != last: print(time.strftime("%H:%M:%S"), RUN, *line, flush=True)
            last = line
            if p["status"] in END: return
        except Exception as e: print(time.strftime("%H:%M:%S"), "retrying after", type(e).__name__, flush=True)
        time.sleep(90)


if __name__ == "__main__":
    while True:
        try: roboflow, rfapi, key = R.sdk(); ws = roboflow.Roboflow(api_key=key).workspace(); break
        except Exception as e:
            if STEP != "watch": raise
            print("retrying after", type(e).__name__, flush=True); time.sleep(90)
    st = R.load(R.STATE) if R.STATE.exists() else {}
    if RUN in SHARE:
        if STEP not in ("train", "watch"): R.stop("nothing is uploaded for this run")
        o = R.load(ROOT / SHARE[RUN][2] / "work/state.json")
        if not st: st = dict(project=o["project"], version=o["version"], verified=o["verified"], known=[t["id"] for t in o["trainings"]]); R.dump(R.STATE, st)
    if ws.url != "3d-sports" or st.get("project", NAME) != NAME: R.stop("wrong workspace or project")
    dict(upload=R.upload, generate=R.generate, verify=R.verify, train=train, watch=watch)[STEP](rfapi, key, ws, st)
