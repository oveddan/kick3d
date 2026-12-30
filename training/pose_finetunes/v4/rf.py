"""The Roboflow side: v2's own steps on this folder's data. Each step runs once; state in work/state.json.
    training/exp_unlabelled/.venv/bin/python -B training/pose_finetunes/v4/rf.py upload | generate | verify | train | epochs [min | done] [seconds]"""
import importlib.util as U, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; V2 = HERE.parents[2] / "training/pose_finetunes/v2"
sys.path.insert(0, str(HERE)); from build import NAMES as N17       # noqa: E402
sys.modules.pop("build")
spec = U.spec_from_file_location("v2_rf", V2 / "rf.py"); R = U.module_from_spec(spec); spec.loader.exec_module(R)
R.HERE, R.DATA, R.STATE, R.NAME, R.NAMES = HERE, HERE / "work/data", HERE / "work/state.json", "kick-pose-v4", N17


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
    if ws.url != "3d-sports" or st.get("project", "kick-pose-v4") != "kick-pose-v4": R.stop("wrong workspace or project")
    dict(upload=R.upload, generate=R.generate, verify=R.verify, train=R.train, epochs=epochs)[sys.argv[1]](rfapi, key, ws, st)
