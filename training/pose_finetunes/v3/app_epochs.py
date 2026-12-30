"""Fetch one training of kick-pose-v2 version 1, per epoch, through the key helper (read only) -> epochs_app.json.
    app_epochs.py [min_epochs | done] [limit_seconds]"""
import sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[2] / "training/exp_unlabelled"))
from shared import dump, sdk     # noqa: E402
ID = "8437a6a89234ad5ae595"


def fetch(rfapi, key, tid, project="kick-pose-v2"):
    import requests
    r = requests.get(rfapi.API_URL + "/3d-sports/%s/1/v2/trainings/get" % project, params=dict(api_key=key, trainingId=tid, includeEpochs="true"), timeout=120)
    if r.status_code != 200: raise SystemExit("STOP %d %s" % (r.status_code, r.text[:500]))
    return r.json()


if __name__ == "__main__":
    want, end = (sys.argv + ["0"])[1], time.time() + int((sys.argv + ["0", "0"])[2]); _, rfapi, key = sdk()
    while True:
        d = fetch(rfapi, key, ID); dump(HERE / "epochs_app.json", d); t = d.get("training", d); s = str(t.get("status")); e = t.get("epochs") or (t.get("results") or {}).get("epochs") or []
        print(time.strftime("%H:%M:%S"), s, len(e), flush=True)
        if s in ("finished", "completed", "failed", "stopped", "cancelled", "error") or (want != "done" and len(e) >= int(want)) or time.time() > end: break
        time.sleep(90)
