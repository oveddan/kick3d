"""Create one private keypoint project and zip-import two folders into it (review sample tagged, then the rest).
Usage: python training/dataset/upload_v2.py <project-name> <review-folder> <rest-folder>"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import upload_roboflow as U
U.install_scrubbing()
name, review, rest = sys.argv[1:4]
from roboflow import Roboflow
ws = Roboflow(api_key=U.read_key()).workspace()
print("workspace:", ws.name, ws.url)
if ws.name.replace(" ", "").lower() != "3dsports":
    raise SystemExit("STOP: wrong workspace")
p = ws.create_project(name, "keypoint-detection", "Private", "player")
print("created:", p.id, p.type, "public=", p.public)
if p.public or p.type != "keypoint-detection":
    raise SystemExit("STOP: not a private keypoint project")
slug = p.id.split("/")[1]
for folder, batch, tags in ((review, "review-sample", ["review"]), (rest, "pulisic-tight-v2", ["v2"])):
    try:
        r = ws.upload_dataset(folder, slug, project_license="Private", project_type="keypoint-detection",
                              use_zip_upload=True, annotation_overwrite=True, batch_name=batch, tags=tags)
        print(batch, "->", U.scrub(r)[:600])
    except Exception as e:
        print(batch, "FAILED:", type(e).__name__, U.scrub(e)[:600]); break
