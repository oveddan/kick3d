"""Watch the two later RF-DETR Pose runs, read only; network errors are retried -> epochs_pose_repeat.json, epochs_pose_api.json. Ends when a run that was going has ended.
    watch_pose.py [limit_minutes] [coco17]    coco17: the run on kick-pose-v4"""
import json, sys, time
from app_epochs import HERE, dump, fetch, sdk
RUNS = {"repeat": dict(parent="c19a8a6624fb82a84042", detector="8ddb7b52eb241120b443", keypoint="2354f9cab1bd9c5eb783"), "api": dict(parent="7a94e8bd5dc24ede4225", detector="1543f36401be49ce4f2d", keypoint="00cd0d6171d64fb2801c")}
if "coco17" in sys.argv: RUNS = {"coco17": dict(parent="97776fe8e69d95f7384f", detector="4d515b60007a31644097", keypoint="bc78f51ce36c5a199a34")}
END = ("finished", "failed", "stopped", "cancelled", "error"); F = lambda n: HERE / ("epochs_pose_%s.json" % n)
if __name__ == "__main__":
    end = time.time() + 60 * float((sys.argv + ["180"])[1]); _, rfapi, key = sdk(); done = lambda n: F(n).exists() and json.loads(F(n).read_text())["parent"].get("status") in END; todo = [n for n in RUNS if not done(n)]; last = {}
    while todo:
        for n in todo:
            try: d = {k: fetch(rfapi, key, i, "kick-pose-v4" if n == "coco17" else "kick-pose-v2") for k, i in RUNS[n].items()}
            except (Exception, SystemExit) as e: print(time.strftime("%H:%M:%S"), n, "retrying after", type(e).__name__, str(e)[:100], flush=True); continue
            dump(F(n), d); now = {k: (v.get("status"), len(v.get("epochs") or []), v.get("exception")) for k, v in d.items()}
            if now != last.get(n): print(time.strftime("%H:%M:%S"), n, now, flush=True)
            last[n] = now
        if any(done(n) for n in todo) or time.time() > end: break
        time.sleep(90)
