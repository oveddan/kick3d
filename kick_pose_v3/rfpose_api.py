"""Start ONE RF-DETR Pose (two-stage) training through the API: detector Small, keypoint Medium, default recipe, version 1. Refuses a second request per project.
    rfpose_api.py start            on kick-pose-v2 (20 joints)
    rfpose_api.py start coco17     the same request on kick-pose-v4 (17 joints)"""
import json, sys, time
from app_epochs import HERE, dump, sdk
V4 = "coco17" in sys.argv; LOG = HERE / ("work/rfpose_api%s.json" % ("_coco17" if V4 else "")); PATH = "/3d-sports/kick-pose-v%d/1/v2/trainings" % (4 if V4 else 2)
BODY = {"modelType": "rfdetr-keypoint-two-stage", "stages": {"detector": {"modelType": "rfdetr-small"}, "keypointHead": {"modelType": "rfpose-medium"}}}
if __name__ == "__main__" and sys.argv[1:2] == ["start"]:
    if LOG.exists(): raise SystemExit("STOP: already asked")
    _, rfapi, key = sdk(); import requests
    ids = lambda: {t["id"]: t for t in requests.get(rfapi.API_URL + PATH, params=dict(api_key=key), timeout=120).json()["trainings"]}
    old = ids(); r = requests.post(rfapi.API_URL + PATH, params=dict(api_key=key), json=BODY, timeout=300)
    dump(LOG, dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), method="POST", path=PATH, body=BODY, status=r.status_code, answer=r.json() if "json" in r.headers.get("content-type", "") else r.text[:2000]))
    print(r.status_code, r.text[:1500]); time.sleep(5); print("new:", json.dumps([t for i, t in ids().items() if i not in old]))
