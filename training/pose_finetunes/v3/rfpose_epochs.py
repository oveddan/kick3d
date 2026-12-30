"""Fetch the two-stage "RF-DETR Pose" training (parent, detector, keypoint head), read only -> epochs_rfpose.json.
    rfpose_epochs.py [min keypoint epochs | done] [limit_seconds]"""
import sys, time
from app_epochs import HERE, dump, fetch, sdk
IDS = dict(parent="320c17520967c8ff6ecb", detector="c6e2bddfde10bedce283", keypoint="0d05e3dc787e02b9c918"); END = ("finished", "completed", "failed", "stopped", "cancelled", "error")
if __name__ == "__main__":
    want, end = (sys.argv + ["0"])[1], time.time() + int((sys.argv + ["0", "0"])[2]); _, rfapi, key = sdk(); last = None
    while True:
        d = {k: fetch(rfapi, key, i) for k, i in IDS.items()}; dump(HERE / "epochs_rfpose.json", d); now = {k: (str(v.get("status")), len(v.get("epochs") or [])) for k, v in d.items()}
        if now != last: print(time.strftime("%H:%M:%S"), now, flush=True)
        last = now
        if d["parent"].get("status") in END or (want != "done" and now["keypoint"][1] >= int(want)) or time.time() > end: break
        time.sleep(90)
