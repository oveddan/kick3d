"""The Roboflow side, one private project per fold. State and every request with its answer are kept in run.json. Nothing is deleted there. Polls are slow and
few, because the key helper's call limit is shared.
    KICK3D_KEYHELPER=http://127.0.0.1:8797 training/exp_unlabelled/.venv/bin/python -B training/ball_detector/rf.py
       upload FOLD | generate FOLD SIDE [augmentation json] | verify FOLD VERSION | recipe FOLD VERSION MODEL | train FOLD VERSION MODEL EPOCHS [mild] | watch [seconds between polls]
BALL_SET=v10 in front of it: the redrawn boxes (build_v2.py), in projects of their own, records in run_v10.json."""
import json, os, shutil, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; V10 = os.environ.get("BALL_SET") == "v10"; RUN = HERE / ("run_v10.json" if V10 else "run.json"); DATA, MANIFEST = HERE / "work" / ("data_v2" if V10 else "data"), HERE / ("manifest_v2.json" if V10 else "manifest.json"); sys.path.insert(0, str(ROOT / "training/exp_unlabelled"))
from shared import SPLITS, dump, load, sdk, sha     # noqa: E402
NAMES, WS, MOST = dict(f1="kick-pose-v9-ball-f1", f2="kick-pose-v9-ball-f2", all="kick-pose-v9-ball"), "3d-sports", 5
if V10: NAMES, MOST = {k: v.replace("v9", "v10") for k, v in NAMES.items()}, 4
ENDED = ("finished", "failed", "stopped", "cancelled", "canceled", "error")
now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
def stop(t): raise SystemExit("STOP: " + t)
S = load(RUN) if RUN.exists() else dict(workspace=WS, folds={}, trainings=[], requests=[])
def note(what, ask, status, answer): S["requests"].append(dict(at=now(), what=what, ask=ask, status=status, answer=answer)); dump(RUN, S)


def upload(rfapi, key, ws, fold):
    m, D, name = load(MANIFEST)["folds"][fold], DATA / fold, NAMES[fold]; f = S["folds"].setdefault(fold, dict(project=None, uploaded=[], versions={}))
    P = load(ROOT / "training/labels/pictures.json")["pictures"]; test = {p["id"] + ".jpg" for p in P if p["split"] != "train"}
    for s in SPLITS:
        if sha(D / s / "_annotations.coco.json") != m["sha256"][s] or sorted(p.name for p in (D / s).glob("*.jpg")) != m["files"][s]: stop(s + " is not what build.py made")
        if any(x.removeprefix("copy_").startswith(("yamal", "pulisic_front")) or x.removeprefix("copy_") in test for x in m["files"][s]): stop("a held-out picture")
    if not f["project"]:
        if [p for p in ws.project_list if name in (p.get("name"), p["id"].split("/")[-1])]: stop(name + " exists already")
        pr = ws.create_project(name, "object-detection", "Private", "ball"); f["project"] = pr.id.split("/")[-1]; note("create project", dict(name=name, type="object-detection", license="Private", annotation="ball"), "ok", dict(id=pr.id, public=pr.public, type=pr.type))
        if pr.public or pr.type != "object-detection": stop("not a private detection project")
    new = {s: [x for x in m["files"][s] if x not in f["uploaded"]] for s in SPLITS}; want = sum(map(len, new.values()))
    if not want: print("nothing new"); return
    with tempfile.TemporaryDirectory(prefix="ball-") as tmp:
        for s, fs in new.items():
            if not fs: continue
            (Path(tmp) / s).mkdir(); d = load(D / s / "_annotations.coco.json"); ims = [i for i in d["images"] if i["file_name"] in set(fs)]; ids = {i["id"] for i in ims}
            for x in fs: shutil.copy(D / s / x, Path(tmp) / s)
            dump(Path(tmp) / s / "_annotations.coco.json", dict(d, images=ims, annotations=[a for a in d["annotations"] if a["image_id"] in ids]))
        a = ws.upload_dataset(tmp, f["project"], project_license="Private", project_type="object-detection", use_zip_upload=True, annotation_overwrite=False, batch_name=name, tags=[name])
    r = a.get("result") or {}; note("upload zip " + fold, {s: len(x) for s, x in new.items()}, a.get("status"), {k: v for k, v in r.items() if not isinstance(v, (list, dict))}); print(json.dumps(a)[:900])
    if a.get("status") != "completed" or r.get("uploaded", 0) != want or r.get("annotated", 0) != want: stop("not all of the %d pictures were taken" % want)
    f["uploaded"] += sorted(x for v in new.values() for x in v); dump(RUN, S)


def generate(rfapi, key, ws, fold, side, augment="{}"):
    f = S["folds"][fold]; q = {"preprocessing": {"auto-orient": True, "resize": {"width": int(side), "height": int(side), "format": "Stretch to"}}, "augmentation": json.loads(augment)}
    v = str(ws.project(f["project"]).generate_version(settings=q)); note("generate " + fold, q, "ok", v)
    for _ in range(40):
        time.sleep(20); d = rfapi.get_version(key, WS, f["project"], v, nocache=True)["version"]
        if not d.get("generating") and d.get("images"): break
    else: stop("version not ready")
    f["versions"][v] = {k: d.get(k) for k in ("images", "splits", "preprocessing", "augmentation")}; dump(RUN, S); print(fold, v, f["versions"][v])


def verify(rfapi, key, ws, fold, v):
    """Asks for the COCO export (a training needs it) and checks that every box came back as sent."""
    import io, re, requests, zipfile
    f = S["folds"][fold]
    for _ in range(40):
        a = rfapi.get_version_export(key, WS, f["project"], v, "coco")
        if "export" in a: break
        time.sleep(20)
    else: stop("no export")
    z = zipfile.ZipFile(io.BytesIO(requests.get(a["export"]["link"], timeout=600).content)); far = missing = n = 0
    for s in SPLITS:
        def boxes(d, name): I = {i["id"]: i for i in d["images"]}; o = {name(i): [] for i in I.values()}; [o[name(I[q["image_id"]])].append((q["bbox"][0] / I[q["image_id"]]["width"], q["bbox"][1] / I[q["image_id"]]["height"])) for q in d["annotations"]]; return o
        got = boxes(json.loads(z.read(s + "/_annotations.coco.json")), lambda i: (i.get("extra") or {}).get("name") or re.sub(r"_jpg\.rf\..*$", ".jpg", i["file_name"])); sent = boxes(load(DATA / fold / s / "_annotations.coco.json"), lambda i: i["file_name"])
        for k in sent: a, b = sorted(sent[k]), sorted(got.get(k, [(9, 9)] * 99)); n += len(a); missing += len(a) != len(b); far += sum(max(abs(p[0] - q[0]), abs(p[1] - q[1])) > .003 for p, q in zip(a, b))
    f["versions"][v]["check"] = dict(boxes=n, moved=far, pictures_with_another_count=missing); dump(RUN, S); print(fold, f["versions"][v]["check"])
    if far or missing: stop("labels did not come back as sent")


def recipe(rfapi, key, ws, fold, v, model): print(json.dumps(rfapi.get_train_recipe(key, WS, S["folds"][fold]["project"], v, model_type=model))[:7000])


MILD = [dict(name="flip", params=dict(horizontal=True, vertical=False, probability=.5)), dict(name="brightness", params=dict(percent=20, brighten=True, darken=True, probability=.4)), dict(name="saturation", params=dict(percent=35, probability=.4)),
        dict(name="hue", params=dict(degrees=12, probability=.3)), dict(name="motion-blur", params=dict(pixels=14, angle=45, hdr_frames=1, probability=.2))]      # made afresh at every step of the training


def train(rfapi, key, ws, fold, v, model, epochs, mild=""):
    import requests
    if len(S["trainings"]) >= MOST: stop("%d trainings were approved" % MOST)
    if "check" not in S["folds"][fold]["versions"].get(v, {}): stop("verify the labels first")
    pr = S["folds"][fold]["project"]; r = rfapi.get_train_recipe(key, WS, pr, v, model_type=model)["template"]; r["hyperparameters"] = dict(r.get("hyperparameters") or {}, epochs=int(epochs))
    if mild: r["online_augmentation"] = dict(r.get("online_augmentation") or {}, splits=["train"], steps=MILD)
    path = "/%s/%s/%s/v2/trainings" % (WS, pr, v); body = dict(modelType=model, epochs=int(epochs), trainRecipe=r)
    a = requests.post(rfapi.API_URL + path, params=dict(api_key=key), json=body, timeout=300); ans = a.json() if "json" in a.headers.get("content-type", "") else a.text[:1500]; note("POST " + path, body, a.status_code, ans); print(a.status_code, str(ans)[:900])
    if a.status_code < 300: S["trainings"].append(dict(id=ans["trainingId"], fold=fold, project=pr, version=v, model=model, epochs=int(epochs), augmentation="mild" if mild else "flip only", started=now(), status="started")); dump(RUN, S)


def watch(rfapi, key, ws, every="600"):
    """Until every training has ended. A sleeping laptop or a network error only delays it."""
    import requests
    while True:
        for t in S["trainings"]:
            if t["status"] in ENDED: continue
            try:
                r = requests.get("%s/%s/%s/%s/v2/trainings/get" % (rfapi.API_URL, WS, t["project"], t["version"]), params=dict(api_key=key, trainingId=t["id"], includeEpochs="true"), timeout=120); r.raise_for_status(); d = r.json(); dump(HERE / ("epochs_%s_%s.json" % (t["fold"], t["id"])), d)
                t["status"] = d["status"]; t["models"] = d.get("models"); dump(RUN, S); print(time.strftime("%H:%M:%S"), t["fold"], d["status"], len(d.get("epochs") or []), d.get("exception"), flush=True)
            except Exception as e: print(time.strftime("%H:%M:%S"), "retrying after", type(e).__name__, str(e)[:120], flush=True)
        if all(t["status"] in ENDED for t in S["trainings"]): return
        time.sleep(float(every))


if __name__ == "__main__":
    roboflow, rfapi, key = sdk(); ws = roboflow.Roboflow(api_key=key).workspace()
    if ws.url != WS: stop("wrong workspace")
    dict(upload=upload, generate=generate, recipe=recipe, verify=verify, train=train, watch=watch)[sys.argv[1]](rfapi, key, ws, *sys.argv[2:])
