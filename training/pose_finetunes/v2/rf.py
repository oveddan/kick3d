"""The Roboflow side, adapted from training/pose_finetunes/v1/rf.py. State in work/state.json; a step that was done is not repeated.

    export KICK3D_KEYHELPER=http://127.0.0.1:8798
    PY=training/exp_unlabelled/.venv/bin/python
    $PY -B training/pose_finetunes/v2/rf.py upload | generate | verify | train | watch
"""
import io, json, re, shutil, sys, tempfile, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; DATA = HERE / "work/data"; STATE = HERE / "work/state.json"
sys.path[:0] = [str(HERE), str(ROOT / "training/exp_unlabelled")]
from build import NAMES                                      # noqa: E402  (this folder's: the 20 joints in the new order)
from shared import SPLITS, dump, load, sdk, sha             # noqa: E402
NAME, TYPE, EPOCHS, SIDE = "kick-pose-v2", "rfdetr-keypoint-preview", 50, 576
SETTINGS = {"preprocessing": {"auto-orient": True, "resize": {"width": SIDE, "height": SIDE, "format": "Stretch to"}}, "augmentation": {}}
now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
def stop(t): raise SystemExit("STOP: " + t)
def remember(st, **k): st.update(k); dump(STATE, st)

def labels(folder):
    d = load(folder / "_annotations.coco.json"); ims = {i["id"]: i for i in d["images"]}
    return {ims[a["image_id"]]["file_name"]: (ims[a["image_id"]]["width"], ims[a["image_id"]]["height"], {n: tuple(a["keypoints"][3 * k:3 * k + 3]) for k, n in enumerate(NAMES)}) for a in d["annotations"]}

def local():
    m = load(HERE / "manifest.json"); test = set(int(f) for f in load(ROOT / "training/dataset/ronaldo_test/marks_frame.json")["frames"])
    for s in SPLITS:
        d = load(DATA / s / "_annotations.coco.json")
        if sha(DATA / s / "_annotations.coco.json") != m["annotations_sha256"][s] or sorted(p.name for p in (DATA / s).glob("*.jpg")) != m["files"][s]: stop(s + " is not what build.py made")
        for i in d["images"]:
            if (i["clip"] == "ronaldo" and i["video_frame"] in test) or (i["clip"] == "pulisic" and i["shot"] == "front"): stop(i["file_name"] + " must not be uploaded")
    return m

def upload(rfapi, key, ws, st):
    m = local(); want = sum(m["totals"][s] for s in SPLITS)
    if st.get("uploaded"): print("already uploaded"); return
    if [p for p in ws.project_list if NAME in (p.get("name"), p["id"].split("/")[-1])]: stop(NAME + " exists already")
    pr = ws.create_project(NAME, "keypoint-detection", "Private", "player"); slug = pr.id.split("/")[-1]
    if pr.public or pr.type != "keypoint-detection" or pr.images: stop("not an empty private keypoint project")
    remember(st, project=slug, created=now())
    with tempfile.TemporaryDirectory(prefix="kick-pose-") as tmp:
        for s in SPLITS: shutil.copytree(DATA / s, Path(tmp) / s)
        a = ws.upload_dataset(tmp, slug, project_license="Private", project_type="keypoint-detection", use_zip_upload=True, annotation_overwrite=False, batch_name=NAME, tags=[NAME])
    dump(HERE / "work/upload.json", a); print(json.dumps(a)[:900]); r = a.get("result") or {}
    if a.get("status") != "completed" or r.get("duplicates") or r.get("uploaded") != want or r.get("annotated") != want: stop("the upload did not take all %d pictures" % want)
    remember(st, uploaded=want)

def generate(rfapi, key, ws, st):
    m = local()
    if not st.get("version"): remember(st, version=str(ws.project(st["project"]).generate_version(settings=SETTINGS)))
    for _ in range(180):
        v = rfapi.get_version(key, ws.url, st["project"], st["version"], nocache=True)["version"]
        if not v.get("generating") and v.get("images"): break
        time.sleep(10)
    else: stop("version not ready")
    print(json.dumps({k: v.get(k) for k in ("images", "splits", "preprocessing", "augmentation")}))
    if any((v.get("splits") or {}).get(s, 0) != m["totals"][s] for s in SPLITS): stop("wrong picture counts")

def verify(rfapi, key, ws, st):
    import requests
    for _ in range(180):
        a = rfapi.get_version_export(key, ws.url, st["project"], st["version"], "coco")
        if "export" in a: break
        time.sleep(10)
    got = requests.get(a["export"]["link"], timeout=300); flags, far, missing = {}, 0, []
    with zipfile.ZipFile(io.BytesIO(got.content)) as z:
        for s in SPLITS:
            d = json.loads(z.read(s + "/_annotations.coco.json")); cats, ims, back = {c["id"]: c.get("keypoints") for c in d["categories"]}, {i["id"]: i for i in d["images"]}, {}
            for a in d["annotations"]:
                im, names, k = ims[a["image_id"]], cats[a["category_id"]], a["keypoints"]
                if names != NAMES: stop("other joint names or another ORDER: %s" % names)
                back[(im.get("extra") or {}).get("name") or re.sub(r"_jpg\.rf\..*$", ".jpg", im["file_name"])] = im["width"], im["height"], {n: tuple(k[3 * i:3 * i + 3]) for i, n in enumerate(names)}
            sent = labels(DATA / s); missing += sorted(set(sent) ^ set(back))
            for n in set(sent) & set(back):
                (sw, sh, x), (gw, gh, y) = sent[n], back[n]
                for j in NAMES:
                    f = "v%d->v%d" % (x[j][2], y[j][2]); flags[f] = flags.get(f, 0) + 1
                    if x[j][2] and y[j][2]: far += max(abs(x[j][0] / sw - y[j][0] / gw), abs(x[j][1] / sh - y[j][1] / gh)) * SIDE > 1.5
    ok = not missing and not far and set(flags) <= {"v0->v0", "v1->v1", "v2->v2"}
    remember(st, verified=dict(ok=ok, flags=flags, moved=far, missing=missing)); print(st["verified"])
    if not ok: stop("labels did not come back as sent")

def train(rfapi, key, ws, st):
    if not (st.get("verified") or {}).get("ok"): stop("verify first")
    where = key, ws.url, st["project"], st["version"]; runs = rfapi.list_trainings_for_version(*where)
    if runs or st.get("trainings"): stop("one training was approved, and there is one already")
    r = rfapi.get_train_recipe(*where, model_type=TYPE)["template"]; r["hyperparameters"] = dict(r.get("hyperparameters") or {}, early_stopping=False, epochs=EPOCHS)
    old = load(ROOT / "training/pose_finetunes/v1/run.json")["recipe"]; bare = lambda q: {k: v for k, v in q.items() if k != "source_version"}
    if bare(old) != bare(r): stop("the recipe is not v1's: " + json.dumps(r))
    a = rfapi.create_training_v2(*where, model_type=TYPE, epochs=EPOCHS, train_recipe=r); print(json.dumps(a))
    remember(st, recipe=r, trainings=[dict(id=a["trainingId"], started=now())], create_answer=a)

def watch(rfapi, key, ws, st):
    last = None
    while True:
        try: run = rfapi.get_training(key, ws.url, st["project"], st["version"], training_id=st["trainings"][-1]["id"])
        except Exception as e: print(now(), "poll failed", str(e)[:200], flush=True); time.sleep(90); continue
        dump(HERE / "work/training.json", run); line = {k: v for k, v in run.items() if isinstance(v, (str, int, float, bool))}
        if line != last: print(now(), json.dumps(line)[:600], flush=True); last = line
        if run.get("end") or run.get("status") in ("finished", "failed", "error", "canceled", "stopped"): break
        time.sleep(90)
    print("ENDED", list(run))

if __name__ == "__main__":
    st = load(STATE) if STATE.exists() else {}; roboflow, rfapi, key = sdk(); ws = roboflow.Roboflow(api_key=key).workspace()
    if ws.url != "3d-sports": stop("wrong workspace " + ws.url)
    dict(upload=upload, generate=generate, verify=verify, train=train, watch=watch)[sys.argv[1]](rfapi, key, ws, st)
