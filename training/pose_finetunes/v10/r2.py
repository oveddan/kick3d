"""The second round (spread, rotation and mirror). One dataset version per set, all in the project kick-pose-v10; answers of the service in work/r2.
    export KICK3D_KEYHELPER=http://127.0.0.1:8796 ; PY="training/exp_unlabelled/.venv/bin/python -B"
    $PY training/pose_finetunes/v10/r2.py recipe VERSION [MODELTYPE] | version VERSION | train VERSION RUN [large|medium [EPOCHS]] | watch [hours]
    ... upload r|m|rm | generate R|M|RM | verify R|M|RM      pictures of build_rm.py under their own tag; a version leaves out every tag it does not want"""
import importlib.util as U, json, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; W = HERE / "work/r2"; sys.path.insert(0, str(ROOT / "training/exp_unlabelled"))
from shared import dump, load, sdk     # noqa: E402
sys.path.insert(0, str(ROOT / 'training/pose_finetunes/v2')); spec = U.spec_from_file_location('v2_rf', ROOT / 'training/pose_finetunes/v2/rf.py'); R = U.module_from_spec(spec); spec.loader.exec_module(R)
BODY = load(ROOT / "training/pose_finetunes/v7/run.json")["request"]["body"]; END = ("finished", "failed", "stopped", "cancelled", "canceled", "error"); RUNS = W / "runs.json"; PROJECT = "/3d-sports/kick-pose-v10"; now = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
import requests                         # noqa: E402
roboflow, rfapi, key = sdk(); STATE = W / 'state.json'; ADD = dict(R='r', M='m', RM='r m rm'); ALL = ('', 'd', 'r', 'm', 'rm'); T = lambda x: 'kick-pose-v10' + x
state = lambda **k: dump(STATE, dict(load(STATE) if STATE.exists() else {}, **k))


def get(path, **p): r = requests.get(rfapi.API_URL + PROJECT + path, params=dict(api_key=key, **p), timeout=120); return r.status_code, r.json() if "json" in r.headers.get("content-type", "") else r.text[:2000]


def upload(s):
    import tempfile, shutil
    st = load(STATE) if STATE.exists() else {}; m = load(HERE / "manifest_rm.json"); ws = roboflow.Roboflow(api_key=key).workspace(); pr = ws.project(T("")); there = 722 + sum(st.get("uploaded_" + x, 0) for x in ("r", "m", "rm")); d = load(HERE / "work/rm" / s / "train/_annotations.coco.json"); ok = set(load(HERE / "manifest_c.json")["files"]["train"])
    for _ in range(40):      # the project's own count lags behind an upload
        if pr.images == there: break
        time.sleep(15); pr = ws.project(T(""))
    assert ws.url == "3d-sports" and not pr.public and pr.images == there and "uploaded_" + s not in st, (pr.images, there)
    assert R.sha(HERE / "work/rm" / s / "train/_annotations.coco.json") == m["annotations_sha256"][s] and all(i["extra"]["made_from"] in ok and "yamal" not in i["file_name"] and "pulisic_front" not in i["file_name"] for i in d["images"])
    with tempfile.TemporaryDirectory(prefix="kick-pose-") as tmp:
        shutil.copytree(HERE / "work/rm" / s / "train", Path(tmp) / "train"); a = ws.upload_dataset(tmp, T(""), project_license="Private", project_type="keypoint-detection", use_zip_upload=True, annotation_overwrite=False, batch_name=T(s), tags=[T(s)])
    dump(W / ("upload_%s.json" % s), a); q = a.get("result") or {}; print(s, a.get("status"), {k: v for k, v in q.items() if k in ("uploaded", "duplicates", "annotated")}, str(q.get("annotationErrors"))[:300]); n = len(d["images"])
    if a.get("status") != "completed" or q.get("duplicates") or q.get("uploaded") != n or q.get("annotated") != n: raise SystemExit("STOP: not all %d taken" % n)
    state(**{"uploaded_" + s: n})


def whole(S):
    """The set a version must hold: c's folders and the added ones, as one."""
    import shutil
    f = HERE / "work/rm/joined" / S
    if not f.exists():
        shutil.copytree(HERE / "work/c/data", f); d = load(f / "train/_annotations.coco.json")
        for s in ADD[S].split():
            e = load(HERE / "work/rm" / s / "train/_annotations.coco.json"); d["images"] += e["images"]; d["annotations"] += e["annotations"]; [shutil.copy(p, f / "train") for p in (HERE / "work/rm" / s / "train").glob("*.jpg")]
        dump(f / "train/_annotations.coco.json", d)
    return f


def generate(S):
    st = load(STATE); assert all("uploaded_" + s in st for s in ADD[S].split()); out = [T(x) for x in ALL if x not in ADD[S].split()]; n = {s: len(load(whole(S) / s / "_annotations.coco.json")["images"]) for s in ("train", "valid", "test")}
    if "version_" + S not in st: state(**{"version_" + S: str(roboflow.Roboflow(api_key=key).workspace().project(T("")).generate_version(settings=dict(R.SETTINGS, preprocessing=dict(R.SETTINGS["preprocessing"], **{"filter-tags": {t: False for t in out}}))))})
    v = load(STATE)["version_" + S]
    for _ in range(360):
        q = get("/" + v)[1]["version"]
        if not q.get("generating") and q.get("images"): break
        time.sleep(10)
    print(S, "version", v, q["splits"], q["preprocessing"], q["augmentation"], "wanted", n); assert all(q["splits"].get(s, 0) == n[s] for s in n), "wrong counts"


def verify(S):
    st = load(STATE); R.DATA = whole(S); R.STATE = W / ("verified_%s.json" % S); R.NAMES = load(HERE / "manifest_c.json")["joints"]; ws = roboflow.Roboflow(api_key=key).workspace(); R.verify(rfapi, key, ws, dict(project=T(""), version=st["version_" + S]))


def train(version, run, size="medium", epochs=None):      # epochs: exactly so many for the pose head, without early stopping
    BODY["stages"]["keypointHead"]["modelType"] = "rfpose-" + size
    if epochs: BODY["stages"]["keypointHead"]["hyperparameters"] = dict(epochs=int(epochs), early_stopping=False)
    runs = load(RUNS) if RUNS.exists() else {}
    if run in runs or len(runs) >= 16: raise SystemExit("STOP: asked already, or 16 trainings used")
    path = PROJECT + "/%s/v2/trainings" % version; a = requests.post(rfapi.API_URL + path, params=dict(api_key=key), json=BODY, timeout=300); ans = a.json() if "json" in a.headers.get("content-type", "") else a.text[:2000]
    dump(W / ("start_%s.json" % run), dict(at=now(), path=path, body=BODY, status=a.status_code, answer=ans)); print(run, a.status_code, str(ans)[:600])
    if a.status_code >= 300: raise SystemExit("STOP: refused")
    runs[run] = dict(version=version, id=ans["trainingId"], started=now()); dump(RUNS, runs)


def watch(hours="6"):
    end, last = time.time() + 3600 * float(hours), {}
    while time.time() < end:
        runs = load(RUNS); over = 0
        for n, t in runs.items():
            f = HERE / ("epochs_%s.json" % n)
            if f.exists() and load(f)["parent"]["status"] in END: over += 1; continue
            try:
                q = lambda i: next(b if s < 300 else (_ for _ in ()).throw(IOError(s)) for s, b in [get("/%s/v2/trainings/get" % t["version"], trainingId=i, includeEpochs="true")])
                p = q(t["id"]); d = dict(parent=p, **{k: q(v["trainingId"]) for k, v in (p.get("stages") or {}).items() if v.get("trainingId")}); dump(f, d); over += p["status"] in END
                line = p["status"], str(p.get("exception"))[:200], [(k, v.get("status"), len(v.get("epochs") or [])) for k, v in d.items() if k != "parent"]
                if last.get(n) is None or p["status"] in END: print(time.strftime("%H:%M:%S"), n, *line, flush=True)
                last[n] = line
            except Exception as e: print(time.strftime("%H:%M:%S"), n, "retrying after", type(e).__name__, str(e)[:80], flush=True)
        if over == len(runs): print("ALL ENDED"); return
        time.sleep(240)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "recipe": print(json.dumps(get("/%s/v2/trainings/recipe" % a[1], **({"modelType": a[2]} if a[2:] else {})), indent=1))
    elif a[0] == "version": print(json.dumps(get("/" + a[1]), indent=1)[:6000])
    else: dict(train=train, watch=watch, upload=upload, generate=generate, verify=verify)[a[0]](*a[1:])
