"""Which change mattered, the upload route or the class list? Two more uploads of the same weights; no training.
    ab.py a | b | watch [minutes]"""
import sys, time
import version2 as V
from version2 import HERE, TYPE, ZIP, dump, load, rf, sdk, stop
A = HERE / "work/ab_a.json"; LOG = HERE / "work/ab_watch.json"; OLD = HERE / "work/upload/roboflow_deploy.zip"      # ZIP: class list fixed; OLD: with background_class83422, as first uploaded
MODELS = {"1 workspace, stray line": "kick-pose-v3-start", "2 workspace, fixed (A)": "kick-pose-v3-start-b", "3 version, stray line (B)": "kick-pose-v2-3-rfdetr-keypoint-preview-t1", "4 version, fixed": "kick-pose-v2-2-rfdetr-keypoint-preview-t1"}


def a(rfapi, key, ws):
    import requests
    if A.exists(): stop("A was already asked")
    path = "/%s/models/prepareUpload" % ws.url; q = dict(modelType=TYPE, modelName="kick-pose-v3-start-b", projectIds="kick-pose-v2", nocache="true")
    r = requests.post(rfapi.API_URL + path, params=dict(q, api_key=key), timeout=120); log = dict(at=rf.now(), method="POST", path=path, query=q, status=r.status_code)
    if r.status_code != 200: dump(A, dict(log, answer=r.text[:2000])); stop("%d %s" % (r.status_code, r.text[:500]))
    with open(ZIP, "rb") as f: p = requests.put(r.json()["url"], data=f, timeout=1800)
    dump(A, dict(log, put_status=p.status_code, put_at=rf.now())); print(load(A))


def b(rfapi, key, ws):
    rf.STATE = HERE / "work/version3.json"; V.ZIP = OLD; st = load(rf.STATE) if rf.STATE.exists() else {}
    V.generate(rfapi, key, ws, st)
    if st["version"] != "3": stop("version %s, not 3" % st["version"])
    V.upload(rfapi, key, ws, st)


def watch(rfapi, key, ws):
    import requests; from roboflow.config import SERVERLESS_URL
    end = time.time() + 60 * float((sys.argv + ["15"])[2]); pic = (HERE.parents[2] / "training/pose_finetunes/v2/work/data/train" / load(HERE / "work/local_check.json")[0]["name"]).read_bytes(); log = load(LOG) if LOG.exists() else []
    get = lambda p: requests.get(rfapi.API_URL + "/3d-sports/kick-pose-v2" + p, params=dict(api_key=key), timeout=120).json()
    while True:
        try:
            listed = {m["name"]: m.get("train") for m in get("/models")}; tr = {n: [t for t in get("/%s/v2/trainings" % n)["trainings"]] for n in "23"}; row = dict(at=rf.now())
            for c, m in MODELS.items():
                t = [x for n in tr for x in tr[n] if m in str(x.get("modelIds"))]
                r = requests.post("%s/3d-sports/%s" % (SERVERLESS_URL, m), params=dict(api_key=key, confidence=5, keypoint_confidence=0), files={"file": ("a.jpg", pic, "image/jpeg")}, timeout=300)
                row[c] = dict(listed=m in listed, train=listed.get(m), record=t and dict(id=t[0]["id"], jobType=t[0]["jobType"], status=t[0]["status"], end=t[0]["end"]), http=r.status_code, answer="" if r.ok else r.text[:200])
            log.append(row); dump(LOG, log); print(row["at"], {c[0]: (v["record"] and v["record"]["status"], v["train"], v["http"]) for c, v in row.items() if c != "at"}, flush=True)
        except Exception as e: print(rf.now(), "poll failed", type(e).__name__, str(e)[:200], flush=True)
        if time.time() > end: break
        time.sleep(60)


if __name__ == "__main__":
    roboflow, rfapi, key = sdk(); ws = roboflow.Roboflow(api_key=key).workspace()
    if ws.url != "3d-sports": stop("wrong workspace")
    dict(a=a, b=b, watch=watch)[sys.argv[1]](rfapi, key, ws)
