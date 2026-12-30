"""Watch the training that started from our uploaded weights; network errors are retried -> epochs_v3.json.
    v3_epochs.py [min_epochs | done] [limit_seconds]"""
import sys, time
from app_epochs import HERE, dump, sdk
ID = "592061e52e59c83048a1"
if __name__ == "__main__":
    want, end = sys.argv[1], time.time() + int(sys.argv[2]); _, rfapi, key = sdk(); import requests
    while True:
        try:
            r = requests.get(rfapi.API_URL + "/3d-sports/kick-pose-v2/4/v2/trainings/get", params=dict(api_key=key, trainingId=ID, includeEpochs="true"), timeout=120); r.raise_for_status(); d = r.json(); dump(HERE / "epochs_v3.json", d)
            n = len(d.get("epochs") or []); print(time.strftime("%H:%M:%S"), d["status"], n, d.get("exception"), flush=True)
            if d["status"] in ("finished", "failed", "stopped", "cancelled") or (want != "done" and n >= int(want)): break
        except Exception as e: print(time.strftime("%H:%M:%S"), "retrying after", type(e).__name__, str(e)[:100], flush=True)
        if time.time() > end: break
        time.sleep(60)
