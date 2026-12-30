"""Save the five Workflows of this folder in the private 3d-sports workspace, as ../save.py does for the others. Creates only; changes and deletes nothing.
    KICK3D_KEYHELPER=http://127.0.0.1:8796 python3 -B pipeline/workflows_hosted/motion/save.py [name ...]"""
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).parent
for name in sys.argv[1:] or sorted(p.stem for p in HERE.glob("kick3d-*.json")):
    spec = json.loads((HERE / (name + ".json")).read_text())
    body = json.dumps({"name": name, "url": name, "template": "{}", "config": json.dumps({"specification": spec}, separators=(",", ":"))}).encode()
    ask = urllib.request.Request(os.environ["KICK3D_KEYHELPER"] + "/sdk/api.roboflow.com/3d-sports/createWorkflow", body, {"X-Keyhelper": "1", "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(ask, timeout=90) as answer:
            kept = json.loads(answer.read())["workflows"]
        print(name, "saved as", kept["url"], "| the definition that came back is", "the same" if json.loads(kept["config"])["specification"] == spec else "NOT the same")
    except urllib.error.HTTPError as error:
        sys.exit("%s not saved: HTTP %d %s" % (name, error.code, error.read()[:500].decode("utf8", "replace")))
