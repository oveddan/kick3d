"""The Roboflow side, with run C's request. Each step runs once; state in work/.
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v10/rf.py upload | generate | verify | train a | train b | watch [hours]
    ... rf.py c upload | generate | verify | train c | watch      training c, on his final labels: version 2 of the same project, limited to its own pictures by their tag (work/c)
    ... rf.py d upload | generate | verify | train d | train d2 | watch      training d: c's pictures as they are there, plus the new ones under their own tag, version 3 (work/d)"""
import importlib.util as U, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / "training/pose_finetunes/v2")); SET = sys.argv[1] if sys.argv[1:2] in (["c"], ["d"]) else ""; FINAL = bool(SET); sys.argv = sys.argv[:1] + sys.argv[1 + FINAL:]; W = HERE / "work" / SET; X = "_" + SET if SET else ""; MAN = HERE / ("manifest%s.json" % X); RUNS = dict(c=["c"], d=["d", "d2"]).get(SET, ["a", "b"]); PLAN = HERE / ("plan%s.md" % X)
spec = U.spec_from_file_location("v2_rf", ROOT / "training/pose_finetunes/v2/rf.py"); R = U.module_from_spec(spec); spec.loader.exec_module(R)
R.HERE, R.DATA, R.STATE, R.NAME = W if FINAL else HERE, W / "data", W / "state.json", "kick-pose-v10"; TAG = "kick-pose-v10" + SET; R.NAMES = R.load(MAN)["joints"]
END = ("finished", "failed", "stopped", "cancelled", "canceled", "error"); BODY = R.load(ROOT / "training/pose_finetunes/v7/run.json")["request"]["body"]


def local():
    m = R.load(MAN); bad = {p["id"] + ".jpg" for p in R.load(ROOT / "training/labels/pictures.json")["pictures"] if p["split"] != "train"}
    for s in R.SPLITS:
        if R.sha(R.DATA / s / "_annotations.coco.json") != m["annotations_sha256"][s] or sorted(p.name for p in (R.DATA / s).glob("*.jpg")) != m["files"][s]: R.stop(s + " is not what build.py made")
        if any(f.removeprefix("copy_") in bad or f.startswith(("yamal", "pulisic_front")) for f in m["files"][s]): R.stop("a held-out picture is in the upload")
    return m


R.local = local


def upload_c(rfapi, key, ws, st):
    """Adds c's pictures beside a/b's, under another tag. Nothing there is changed or removed; version 1 is frozen."""
    import shutil, tempfile
    m = local(); want = m["added"] if SET == "d" else sum(m["totals"].values()); there = 593 if SET == "d" else 298; pr = ws.project("kick-pose-v10")
    if st.get("uploaded") or pr.public or pr.images != there: R.stop("uploaded already, or the project is not as the last run left it: %s" % pr.images)
    R.remember(st, project="kick-pose-v10", started=R.now())
    with tempfile.TemporaryDirectory(prefix="kick-pose-") as tmp:
        for s in (["train"] if SET == "d" else R.SPLITS): shutil.copytree(W / "new" / s if SET == "d" else R.DATA / s, Path(tmp) / s)
        a = ws.upload_dataset(tmp, "kick-pose-v10", project_license="Private", project_type="keypoint-detection", use_zip_upload=True, annotation_overwrite=False, batch_name=TAG, tags=[TAG])
    R.dump(W / "upload.json", a); q = a.get("result") or {}; print(a.get("status"), {k: v for k, v in q.items() if k in ("uploaded", "duplicates", "annotated")}, str(q.get("annotationErrors"))[:300])
    if a.get("status") != "completed" or q.get("duplicates") or q.get("uploaded") != want or q.get("annotated") != want: R.stop("the upload did not take all %d pictures" % want)
    R.remember(st, uploaded=want)


if FINAL: R.upload = upload_c; R.SETTINGS = dict(R.SETTINGS, preprocessing=dict(R.SETTINGS["preprocessing"], **{"filter-tags": {"kick-pose-v10": False} if SET == "d" else {TAG: True, "kick-pose-v10": False}}))


def train(rfapi, key, ws, st):
    import requests
    which = sys.argv[2]; log = W / ("start_%s.json" % which)
    if which not in RUNS or log.exists() or len(st.get("trainings", [])) != RUNS.index(which): R.stop("already asked, or out of turn")
    if not (st.get("verified") or {}).get("ok") or not PLAN.exists(): R.stop("verify first, and have a plan")
    path = "/3d-sports/%s/%s/v2/trainings" % (st["project"], st["version"]); a = requests.post(rfapi.API_URL + path, params=dict(api_key=key), json=BODY, timeout=300); ans = a.json() if "json" in a.headers.get("content-type", "") else a.text[:2000]
    R.dump(log, dict(at=R.now(), method="POST", path=path, body=BODY, status=a.status_code, answer=ans)); print(a.status_code, str(ans)[:900])
    if a.status_code >= 300: R.stop("refused")
    R.remember(st, trainings=st.get("trainings", []) + [dict(run=which, id=ans["trainingId"], started=R.now())])


def watch(rfapi, key, ws, st):
    import requests
    base = "%s/3d-sports/%s/%s/v2/trainings" % (rfapi.API_URL, st["project"], st["version"]); end, last = time.time() + 3600 * float((sys.argv + ["6"])[2]), {}
    def get(i): r = requests.get(base + "/get", params=dict(api_key=key, trainingId=i, includeEpochs="true"), timeout=120); r.raise_for_status(); return r.json()
    while time.time() < end:
        over = 0
        for t in st["trainings"]:
            try:
                p = get(t["id"]); d = dict(parent=p, **{k: get(v["trainingId"]) for k, v in (p.get("stages") or {}).items() if v.get("trainingId")}); R.dump(HERE / ("epochs_%s.json" % t["run"]), d); over += p["status"] in END
                line = p["status"], str(p.get("exception"))[:300], [(k, v.get("status"), len(v.get("epochs") or [])) for k, v in d.items() if k != "parent"]
                if last.get(t["run"]) != line: print(time.strftime("%H:%M:%S"), t["run"], *line, flush=True)
                last[t["run"]] = line
            except Exception as e: print(time.strftime("%H:%M:%S"), "retrying after", type(e).__name__, flush=True)
        if over == len(st["trainings"]): print("ALL ENDED"); return
        time.sleep(180)


if __name__ == "__main__":
    roboflow, rfapi, key = R.sdk(); ws = roboflow.Roboflow(api_key=key).workspace(); st = R.load(R.STATE) if R.STATE.exists() else {}
    if ws.url != "3d-sports" or st.get("project", R.NAME) != R.NAME: R.stop("wrong workspace or project")
    dict(upload=R.upload, generate=R.generate, verify=R.verify, train=train, watch=watch)[sys.argv[1]](rfapi, key, ws, st)
