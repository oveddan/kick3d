"""The Roboflow side, with run C's request. Each step runs once; state in work/.
    training/exp_unlabelled/.venv/bin/python -B kick_pose_v10/rf.py upload | generate | verify | train a | train b | watch [hours]"""
import importlib.util as U, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "kick_pose_v2"))
spec = U.spec_from_file_location("v2_rf", ROOT / "kick_pose_v2/rf.py"); R = U.module_from_spec(spec); spec.loader.exec_module(R)
R.HERE, R.DATA, R.STATE, R.NAME = HERE, HERE / "work/data", HERE / "work/state.json", "kick-pose-v10"; R.NAMES = R.load(HERE / "manifest.json")["joints"]
END = ("finished", "failed", "stopped", "cancelled", "canceled", "error"); BODY = R.load(ROOT / "kick_pose_v7/run.json")["request"]["body"]


def local():
    m = R.load(HERE / "manifest.json"); bad = {p["id"] + ".jpg" for p in R.load(ROOT / "labels/pictures.json")["pictures"] if p["split"] != "train"}
    for s in R.SPLITS:
        if R.sha(R.DATA / s / "_annotations.coco.json") != m["annotations_sha256"][s] or sorted(p.name for p in (R.DATA / s).glob("*.jpg")) != m["files"][s]: R.stop(s + " is not what build.py made")
        if any(f.removeprefix("copy_") in bad or f.startswith(("yamal", "pulisic_front")) for f in m["files"][s]): R.stop("a held-out picture is in the upload")
    return m


R.local = local


def train(rfapi, key, ws, st):
    import requests
    which = sys.argv[2]; log = HERE / ("work/start_%s.json" % which)
    if which not in ("a", "b") or log.exists() or len(st.get("trainings", [])) != "ab".index(which): R.stop("already asked, or out of turn")
    if not (st.get("verified") or {}).get("ok") or not (HERE / "plan.md").exists(): R.stop("verify first, and have a plan")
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
