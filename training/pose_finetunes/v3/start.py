"""Start the ONE training: v2's data and settings, `checkpoint` = our uploaded model, on version 4 (identical to version 1). Refuses to run twice. State in work/start_v4.json.
    start.py [checkpoint id]"""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[2] / "training/exp_unlabelled"))
from shared import dump, load, sdk     # noqa: E402
KNOWN = {"b85fcc98d96ee292fc07"}; LOG = HERE / "work/start_v4.json"; PATH = "/3d-sports/kick-pose-v2/4/v2/trainings"
if __name__ == "__main__":
    ck = ([a for a in sys.argv if a != "--dry"] + ["3d-sports/kick-pose-v2-4-rfdetr-keypoint-preview-t1"])[1]; _, rfapi, key = sdk(); import requests
    log = load(LOG) if LOG.exists() else []
    if any(x["status"] < 300 or x["status"] >= 500 for x in log) or len(log) >= 1: raise SystemExit("STOP: already started, unclear, or already asked")
    ids = lambda: {t["id"] for t in requests.get(rfapi.API_URL + PATH, params=dict(api_key=key), timeout=120).json()["trainings"]}
    if ids() != KNOWN: raise SystemExit("STOP: the version's trainings are not the one known one: %s" % ids())
    r = rfapi.get_train_recipe(key, "3d-sports", "kick-pose-v2", "4", model_type="rfdetr-keypoint-preview")["template"]; r["hyperparameters"] = dict(r.get("hyperparameters") or {}, early_stopping=False, epochs=50)
    v2 = load(HERE.parents[2] / "training/pose_finetunes/v2/run.json")["recipe"]; same = lambda q: dict(q, source_version=dict(q["source_version"], version_id="-"))
    if same(r) != same(v2): raise SystemExit("STOP: the recipe is not v2's: %s" % r)
    body = dict(modelType="rfdetr-keypoint-preview", checkpoint=ck, epochs=50, trainRecipe=r)
    if "--dry" in sys.argv: raise SystemExit("dry run: recipe is v2's")
    r = requests.post(rfapi.API_URL + PATH, params=dict(api_key=key), json=body, timeout=300)
    log.append(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), method="POST", path=PATH, body=body, status=r.status_code, answer=r.json() if "json" in r.headers.get("content-type", "") else r.text[:2000])); dump(LOG, log)
    print(r.status_code, r.text[:1500]); time.sleep(5); print("new trainings:", ids() - KNOWN)
