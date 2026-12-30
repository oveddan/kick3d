"""Saves definitions/VARIANT.json as a new Workflow NAME in 3d-sports. Creates only.

    KICK3D_KEYHELPER=... python3 -B .../save_variant.py VARIANT NAME
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

variant, name = sys.argv[1:]
definition = json.loads((Path(__file__).resolve().parent / "definitions" / (variant + ".json")).read_text())
config = json.dumps({"specification": definition}, separators=(",", ":"))
body = json.dumps({"name": name, "url": name, "template": "{}", "config": config}).encode()
request = urllib.request.Request(
    os.environ["KICK3D_KEYHELPER"] + "/sdk/api.roboflow.com/3d-sports/createWorkflow", body,
    {"X-Keyhelper": "1", "Content-Type": "application/json"}, method="POST")
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=90) as answer:
        kept = json.loads(answer.read())["workflows"]
    same = json.loads(kept["config"])["specification"] == definition
    print(name, "saved as", kept["url"], "the same definition came back:", same)
except urllib.error.HTTPError as error:
    sys.exit("%s not saved: HTTP %d %s" % (name, error.code, error.read()[:400].decode()))
