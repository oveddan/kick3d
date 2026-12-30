"""One-picture test of Roboflow's server-side zip import into an EXISTING project (never creates one).
Usage: python training/dataset/zip_import_test.py <folder> <project-slug>"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import upload_roboflow as U
U.install_scrubbing()
folder, slug = sys.argv[1], sys.argv[2]
from roboflow import Roboflow
key = U.read_key()
ws = Roboflow(api_key=key).workspace()
print("workspace:", ws.name, ws.url)
if ws.name.replace(" ", "").lower() != "3dsports":
    raise SystemExit("STOP: wrong workspace")
try:
    p = ws.project(slug)
except Exception as e:
    raise SystemExit(f"STOP: project {slug} not found, not creating one: {U.scrub(e)[:200]}")
print("project:", p.id, p.type, "public=", p.public)
if p.public or p.type != "keypoint-detection":
    raise SystemExit("STOP: not a private keypoint project")
try:
    r = ws.upload_dataset(folder, slug, project_license="Private", project_type="keypoint-detection",
                          use_zip_upload=True, annotation_overwrite=True, batch_name=(sys.argv[3] if len(sys.argv) > 3 else "zip-import-test"))
    print("result:", U.scrub(r)[:1500])
except Exception as e:
    print("FAILED:", type(e).__name__, U.scrub(e)[:800])
