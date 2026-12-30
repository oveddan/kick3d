"""Upload work/upload as a named model of the kick-pose-v2 project, the way the SDK's Workspace.deploy_model does (roboflow 1.7.5), but stopping at the first error.

    export KICK3D_KEYHELPER=http://127.0.0.1:8798
    training/pose_finetunes/local/.venv/bin/python -B training/pose_finetunes/v3/upload.py
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; UP = HERE / "work/upload"; LOG = HERE / "work/upload.json"
sys.path.insert(0, str(ROOT / "training/exp_unlabelled"))
from shared import dump, load, sdk     # noqa: E402
TYPE, NAME, PROJECT, WS = "rfdetr-keypoint-preview", "kick-pose-v3-start", "kick-pose-v2", "3d-sports"

_, rfapi, key = sdk(); import requests                                                     # noqa: E402
from roboflow.util.model_processor import package_custom_weights_interactive, validate_model_type_for_project     # noqa: E402
if LOG.exists() and load(LOG).get("sent"): raise SystemExit("already uploaded")
b = package_custom_weights_interactive(TYPE, str(UP), "weights.pt", build_dir=str(UP)); validate_model_type_for_project(b.model_type, "keypoint-detection", PROJECT)
print("packaged", b.model_type, b.archive_path.name, b.archive_path.stat().st_size >> 20, "MB")
path = "/%s/models/prepareUpload" % WS; q = dict(modelType=b.model_type, modelName=NAME, projectIds=PROJECT, nocache="true")
r = requests.post(rfapi.API_URL + path, params=dict(q, api_key=key), timeout=120); out = dict(request=dict(method="POST", host="api.roboflow.com", path=path, query=q), status=r.status_code)
if r.status_code != 200: dump(LOG, dict(out, answer=r.text[:2000])); raise SystemExit("STOP %d %s" % (r.status_code, r.text[:600]))
d = r.json(); out["answer_fields"] = sorted(d); print("answer fields", sorted(d))           # the signed address is not printed or kept
with open(b.archive_path, "rb") as f: p = requests.put(d["url"], data=f, timeout=1800)
dump(LOG, dict(out, put_status=p.status_code, sent=p.ok)); print("PUT", p.status_code, "" if p.ok else p.text[:400])
