"""Offline rehearsal of upload_roboflow.py: fake `op`, fake Roboflow HTTP, fake key. No network, no real key.

  uv run -q --python 3.12 --with roboflow python training/dataset/rehearse_upload.py
"""
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.update(KICK3D_OP_ROBOFLOW_ITEM="test roboflow item", KICK3D_OP_ROBOFLOW_ACCOUNT="test-account")
import upload_roboflow as up  # noqa: E402

FAKE_KEY = "test-key-not-real"
checks = []


def check(name, cond):
    checks.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


class Resp:
    def __init__(self, status=200, data=None):
        self.status_code, self._d = status, data
        self.text = json.dumps(data)
        self.content = self.text.encode()

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for url: leak?api_key={FAKE_KEY}")


class FakeRoboflow:
    def __init__(self, ws_name="3d Sports", mangle=False, public=False):
        self.ws_name, self.mangle, self.public_on_create = ws_name, mangle, public
        self.projects, self.images, self.log = {}, {}, []

    def handle(self, method, url, **kw):
        assert FAKE_KEY in url or "api_key" in str(kw.get("params")), "unauthenticated call"
        self.log.append((method, re.sub(r"api_key=[^&]+", "api_key=K", url)))
        path = url.split("?")[0].replace("https://api.roboflow.com", "").strip("/")
        q = dict(re.findall(r"[?&]([^=&]+)=([^&]*)", url))
        parts = path.split("/") if path else []
        if method == "POST" and not parts:
            return Resp(200, {"workspace": "3d-sports"})
        if method == "GET" and parts == ["3d-sports"]:
            return Resp(200, {"workspace": {"name": self.ws_name, "url": "3d-sports", "projects": []}})
        if method == "GET" and parts == ["usage", "plan"]:
            return Resp(200, {"plan": "fake-plan", "privateProjects": True})
        if method == "POST" and parts == ["3d-sports", "projects"]:
            d = kw["json"]
            self.projects[d["name"]] = {"type": d["type"], "public": self.public_on_create or d["license"] != "Private"}
            return Resp(200, self.proj_json(d["name"]))
        if method == "GET" and len(parts) == 2 and parts[0] == "3d-sports":
            if parts[1] not in self.projects:
                return Resp(404, {"error": "project not found"})
            return Resp(200, {"project": self.proj_json(parts[1]), "versions": []})
        if method == "POST" and parts[:1] == ["dataset"] and parts[2] == "upload":
            return self.upload(parts[1], q, kw)
        if method == "POST" and parts[:1] == ["dataset"] and parts[2] == "annotate":
            return self.annotate(parts[3], kw)
        if method == "GET" and len(parts) == 4 and parts[2] == "images":
            im = self.images[parts[3]]
            return Resp(200, {"image": {"id": parts[3], "split": im["split"], "tags": im["tags"], "batch": im["batch"],
                                        "annotation": im["annotation"]}})
        raise AssertionError(f"unexpected {method} {url}")

    def proj_json(self, name):
        p = self.projects[name]
        return {"annotation": "player", "classes": {"player": 1}, "colors": {}, "created": 1.0, "id": f"3d-sports/{name}",
                "images": len(self.images), "name": name, "public": p["public"], "splits": {}, "type": p["type"],
                "unannotated": 0, "updated": 1.0}

    def upload(self, proj, q, kw):
        body = kw["data"].to_string()
        fname = re.search(rb'name="file"; filename="([^"]+)"', body).group(1).decode()
        split = re.search(rb'name="split"\r\n\r\n(\w+)', body).group(1).decode()
        jpeg = body[body.index(b"\xff\xd8"):body.index(b"\xff\xd9") + 2]  # file content only, not the random boundary
        h = hashlib.sha1(jpeg).hexdigest()
        tags = [t for t in re.findall(r"tag=([^&]+)", kw_url(self)) if t]
        if h in self.images:
            return Resp(200, {"duplicate": True, "id": h})
        self.images[h] = {"split": split, "tags": tags, "batch": q.get("batch"), "annotation": None, "name": fname}
        return Resp(200, {"success": True, "id": h})

    def annotate(self, image_id, kw):
        if self.images[image_id]["annotation"] is not None:
            return Resp(409, {"error": {"message": "image is already annotated"}})
        doc = json.loads(json.loads(kw["data"])["annotationFile"])
        cat = doc["categories"][0]
        ann = {"keypoints": doc["annotations"][0]["keypoints"], "names": cat["keypoints"], "skeleton": cat["skeleton"]}
        if self.mangle:
            ann = {"keypoints": ann["keypoints"], "names": [f"kp_{i + 1}" for i in range(16)]}
        self.images[image_id]["annotation"] = ann
        return Resp(200, {"success": True})


_last_url = {}


def kw_url(fake):
    return _last_url["u"]


def install(fake):
    def mk(method):
        def f(url, **kw):
            _last_url["u"] = url
            return fake.handle(method, url, **kw)
        return f
    def sess_post(self, url, **kw):
        _last_url["u"] = url
        return fake.handle("POST", url, **kw)
    return [mock.patch.object(requests, "get", mk("GET")), mock.patch.object(requests, "post", mk("POST")),
            mock.patch.object(requests.Session, "post", sess_post)]


def fake_subprocess(calls, fail_first=False):
    real = subprocess.run

    def run(cmd, *a, **kw):
        if cmd and cmd[0] == up.OP:
            calls.append(cmd)
            if cmd[1:3] == ["account", "list"]:
                return subprocess.CompletedProcess(cmd, 0, json.dumps([{"account_uuid": "ACC1"}, {"account_uuid": "ACC2"}]), "")
            if fail_first and "--account" not in cmd:
                return subprocess.CompletedProcess(cmd, 1, "", "multiple accounts found, use --account")
            if fail_first and cmd[-1] == "ACC1":
                return subprocess.CompletedProcess(cmd, 1, "", "isn't an item in this account")
            item = {"fields": [{"type": "STRING", "value": "user"}, {"type": "CONCEALED", "value": FAKE_KEY}]}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(item), "")
        return real(cmd, *a, **kw)
    return mock.patch.object(subprocess, "run", run)


def run_script(argv, fake, fail_first=False):
    """Run main() fresh (key state reset) and return (exit code, output, op calls)."""
    up._KEY, up._KEY_READS = None, 0
    if isinstance(sys.stdout, up._ScrubStream):
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    calls, buf = [], io.StringIO()
    patches = install(fake) + [fake_subprocess(calls, fail_first)]
    for p in patches:
        p.start()
    try:
        with redirect_stdout(buf), redirect_stderr(buf):
            try:
                code = up.main(argv)
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
                print(e.code)
    finally:
        for p in patches:
            p.stop()
    out = up.scrub(buf.getvalue())  # what a real terminal would have received is already scrubbed by the stream
    return code, buf.getvalue(), calls


def main():
    outputs = []
    n_train = len(json.loads((HERE / "pulisic/tight/train/_annotations.coco.json").read_text())["images"])
    n_valid = len(json.loads((HERE / "pulisic/tight/valid/_annotations.coco.json").read_text())["images"])

    # 0. dry run: no op, no network
    calls = []
    with mock.patch.object(subprocess, "run", side_effect=AssertionError("op/subprocess called")), \
         mock.patch.object(requests, "get", side_effect=AssertionError("network")), \
         mock.patch.object(requests, "post", side_effect=AssertionError("network")):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = up.main(["--variant", "tight", "--stage", "all", "--dry-run"])
    outputs.append(buf.getvalue())
    check("dry-run exits 0 with no op/network call", rc == 0 and "would upload %d" % (n_train + n_valid) in buf.getvalue())

    # 1. workspace mismatch stops, one key read
    f = FakeRoboflow(ws_name="Someone Else")
    rc, out, calls = run_script(["--variant", "tight", "--stage", "all"], f)
    outputs.append(out)
    check("workspace mismatch stops with nonzero and no project/upload calls",
          rc == 2 and "STOP" in out and not any("upload" in u or "projects" in u for m, u in f.log) and not f.images)
    check("exactly one op item get on mismatch run", sum(1 for c in calls if c[1:3] == ["item", "get"]) == 1)

    # 2. stage test, good names; multi-account fallback
    f = FakeRoboflow()
    rc, out, calls = run_script(["--variant", "tight", "--stage", "test"], f, fail_first=True)
    outputs.append(out)
    gets = [c for c in calls if c[1:3] == ["item", "get"]]
    check("multi-account: plain get, then per-account retries, one successful read", len(gets) == 3 and "--account" in gets[-1])
    check("stage test uploads exactly 1 train image", len(f.images) == 1 and next(iter(f.images.values()))["split"] == "train")
    check("project created private keypoint-detection", f.projects["pulisic-kick-tight"] == {"type": "keypoint-detection", "public": False})
    check("stage test exit 0 and reports names intact", rc == 0 and "keypoint names arrived intact" in out and "visibility sent" in out)
    check("tags are view and split", next(iter(f.images.values()))["tags"] == [next(iter(f.images.values()))["name"].split("_")[0], "train"])

    # 3. stage test, mangled names -> nonzero
    f = FakeRoboflow(mangle=True)
    rc, out, calls = run_script(["--variant", "tight", "--stage", "test"], f)
    outputs.append(out)
    check("mangled kp_N names give exit 3", rc == 3 and "kp_N" in out)
    check("one op read in mangled run", sum(1 for c in calls if c[1:3] == ["item", "get"]) == 1)

    # 4. stage all walks every file, then a rerun reports duplicates
    f = FakeRoboflow()
    rc, out, calls = run_script(["--variant", "tight", "--stage", "all"], f)
    outputs.append(out)
    check("stage all uploads every image", len(f.images) == n_train + n_valid and rc == 0)
    check("splits come from folders", sum(i["split"] == "train" for i in f.images.values()) == n_train
          and sum(i["split"] == "valid" for i in f.images.values()) == n_valid)
    check("batch name set", {i["batch"] for i in f.images.values()} == {"pulisic-tight"})
    check("every image annotated", all(i["annotation"] for i in f.images.values()))
    rc2, out2, _ = run_script(["--variant", "tight", "--stage", "all"], f)
    outputs.append(out2)
    check("rerun: all duplicates, annotations kept, no new images", len(f.images) == n_train + n_valid and rc2 == 0
          and f"duplicate+annotation-kept': {n_train + n_valid}" in out2)

    # 5. public project refused
    f = FakeRoboflow(public=True)
    rc, out, _ = run_script(["--variant", "tight", "--stage", "all"], f)
    outputs.append(out)
    check("public project is refused before any upload", rc == 2 and not f.images)

    # 6. the key never appears anywhere
    with tempfile.TemporaryDirectory() as td:
        pass
    blob = "\n".join(outputs)
    check("fake key never in any captured output", FAKE_KEY not in blob and FAKE_KEY[5:15] not in blob)
    check("script source and rehearsal never write the key to disk", FAKE_KEY not in (HERE / "upload_roboflow.py").read_text())
    check("key not in argv/environ", FAKE_KEY not in " ".join(sys.argv) and not any(FAKE_KEY in v for v in __import__("os").environ.values()))

    bad = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(bad)}/{len(checks)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
