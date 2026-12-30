"""Rehearsal of the whole chain with fake Roboflow and fal servers on 127.0.0.1, a fake `op` and fake keys. No real key, no network, no money.

    uv run -q python pipeline/ronaldo/auto/rehearse.py [--work DIR]

Works on a copy of plan.json in a throwaway folder; nothing under pipeline/ronaldo/auto is written. The fake Roboflow cuts "players" out of the picture it is really
sent, by colour (teal and non-grass blobs), so track.py is exercised on real pictures. That says nothing about how good SAM 3's outlines will be.
Every child process may open sockets to 127.0.0.1 only, and its `op` is a script that writes a line per call.
"""
import argparse
import base64
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RF, FAL = "test-roboflow-key-not-real", "test-fal-key:not-real"
OP_NAMES = {"KICK3D_OP_ROBOFLOW_ITEM": "test roboflow item", "KICK3D_OP_ROBOFLOW_ACCOUNT": "test-account", "KICK3D_OP_FAL_ITEM": "test fal item", "KICK3D_OP_FAL_ACCOUNT": "test-account"}
DRIVER = '''
import socket, sys
sys.dont_write_bytecode = True
real = socket.socket.connect
def only_local(self, addr):
    if isinstance(addr, tuple) and addr[0] != "127.0.0.1": raise RuntimeError(f"REHEARSAL: connection to {addr[0]} blocked")
    return real(self, addr)
socket.socket.connect = only_local
sys.path.insert(0, %(here)r)
name = sys.argv[1]
mod = __import__(name)
for m in ("S", "R"):
    if hasattr(mod, m): getattr(mod, m).OP = %(op)r
sys.exit(mod.main(sys.argv[2:]))
'''
OP = '''#!/bin/sh
echo "$*" >> "%(log)s"
case "$*" in
  *"test roboflow item"*) echo '{"fields":[{"type":"CONCEALED","value":"%(rf)s"}]}';;
  *"test fal item"*) echo '%(fal)s';;
  *) exit 1;;
esac
'''


def blobs(img):
    """Polygons of teal blobs, then of other things that are not grass."""
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); out = []
    teal = cv2.inRange(h, (90, 70, 25), (118, 255, 255)); grass = cv2.inRange(h, (30, 60, 30), (75, 255, 255))
    for m, conf in ((teal, 0.8), (cv2.bitwise_not(grass | teal), 0.9)):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7)))
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if 250 < cv2.contourArea(c) < 0.1 * m.size:
                out.append({"masks": [c[:, 0].tolist()], "confidence": conf, "format": "polygon"})
    return out


class Stub:
    def __init__(self):
        self.seg = self.fal = self.bad = 0; self.fail_seg, self.fail_fal, self.refuse = {3}, {2}, False; self.log = []
        stub = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def send(self, code, obj):
                b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

            def do_GET(self):
                if self.headers.get("Authorization") != f"Key {FAL}": stub.bad += 1; return self.send(401, {})
                if self.path.endswith("/status"): return self.send(200, {"status": "COMPLETED"})
                k = [[float(i), float(i)] for i in range(70)]
                self.send(200, {"metadata": {"num_people": 1, "people": [{"person_id": 0, "focal_length": 900.0, "pred_cam_t": [0, 0, 5], "keypoints_2d": k,
                                "keypoints_3d": [[*p, 0.0] for p in k]}]}, "meshes": [{"url": f"{stub.base}/mesh.ply"}], "echo": self.headers.get("Authorization")})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); auth = self.headers.get("Authorization")
                if self.path == "/sam3/concept_segment":
                    if auth != f"Bearer {RF}": stub.bad += 1; return self.send(401, {})
                    if stub.refuse: return self.send(401, {"error": f"no such key {auth}"})
                    stub.seg += 1
                    if stub.seg in stub.fail_seg: return self.send(503, {"error": f"hiccup, you sent {auth}"})
                    assert body["prompts"] == [{"type": "text", "text": "soccer player"}] and body["format"] == "polygon"
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(body["image"]["value"]), np.uint8), 1)
                    return self.send(200, {"prompt_results": [{"prompt_index": 0, "predictions": blobs(img)}]})
                if self.path == "/fal-ai/sam-3/3d-body":
                    if auth != f"Key {FAL}": stub.bad += 1; return self.send(401, {})
                    stub.fal += 1
                    if stub.fal in stub.fail_fal: return self.send(503, {"error": f"hiccup, you sent {auth}"})
                    a, m = (cv2.imdecode(np.frombuffer(base64.b64decode(body[k].split(",")[1]), np.uint8), -1) for k in ("image_url", "mask_url"))
                    stub.log.append(a.shape[:2] == m.shape[:2] and min(a.shape[:2]) >= 256 and set(np.unique(m)) == {0, 255})
                    r = f"{stub.base}/fal-ai/sam-3/requests/{stub.fal}"
                    return self.send(200, {"request_id": str(stub.fal), "status_url": r + "/status", "response_url": r})
                stub.bad += 1; self.send(404, {})
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "kick3d_ronaldo_rehearsal"))
    w = Path(ap.parse_args().work); shutil.rmtree(w, ignore_errors=True); root = w / "auto"; root.mkdir(parents=True)
    shutil.copy(HERE / "plan.json", root); n = len(json.loads((root / "plan.json").read_text())["frames"])
    oplog, op, drv, stub = w / "op.log", w / "op", w / "driver.py", Stub()
    op.write_text(OP % {"log": oplog, "rf": RF, "fal": FAL}); op.chmod(0o755); drv.write_text(DRIVER % {"here": str(HERE), "op": str(op)})
    res, texts = [], []

    def check(name, ok, detail=""):
        res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)

    def run(*args):
        """-> exit code, `op` calls, text"""
        oplog.write_text("")
        host = {"seg_all": ["--host", stub.base], "run_body": ["--base-url", stub.base, "--poll", "0.01"]}.get(args[0], [])
        p = subprocess.run([sys.executable, str(drv), args[0], "--root", str(root), *host, *args[1:]], capture_output=True, text=True, env=dict(os.environ, **OP_NAMES))
        texts.append(p.stdout + p.stderr)
        return p.returncode, len(oplog.read_text().splitlines()), p.stdout + p.stderr
    files = lambda: sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())   # noqa: E731
    before = {p: p.stat().st_mtime_ns for p in HERE.rglob("*") if p.is_file()}

    f0 = files(); rc, k, t = run("seg_all", "--dry-run")
    check("seg_all dry run: no key read, nothing sent, nothing written; prints host and number of calls",
          rc == 0 and k == 0 and stub.seg == 0 and files() == f0 and "will contact: 127.0.0.1" in t and f"{n} calls to make" in t)
    rc, k, t = run("seg_all", "--max-calls", "10")
    check("seg_all cap: exactly 10 calls made (one a retry after a 503), exit 2, one key read", rc == 2 and stub.seg == 10 and k == 1 and "cap of 10" in t, f"calls {stub.seg}, key reads {k}")
    stub.refuse = True; rc, k, t = run("seg_all"); stub.refuse = False
    check("seg_all stops at the first refused key", rc == 1 and k == 1 and t.count("FAILED") == 1)
    have = {p: p.stat().st_mtime_ns for p in (root / "seg").glob("*_*.json") if json.loads(p.read_text())["ok"]}
    rc, k, t = run("seg_all")
    check("seg_all resume: only the missing frames sent, finished files untouched, one key read",
          rc == 0 and k == 1 and stub.seg == n + 1 and len(have) == 9 and all(p.stat().st_mtime_ns == v for p, v in have.items()), f"{n} frames, {stub.seg} calls, {len(have)} kept")
    rc, k, t = run("seg_all"); check("seg_all when all is cached: no key read, nothing sent", rc == 0 and k == 0 and stub.seg == n + 1)

    rc, k, t = run("track"); idx = json.loads((root / "index.json").read_text())["entries"] if (root / "index.json").exists() else []
    print("    " + t.strip().replace("\n", "\n    "))
    good = [e for e in idx if (m := cv2.imread(str(root / "crops" / f"{e['id']}_mask.png"), -1)) is not None and list(m.shape) == e["sent"] and min(e["sent"]) >= 256
            and cv2.imread(str(root / "crops" / f"{e['id']}.jpg")).shape[:2] == m.shape]
    check("track: runs without a key, every entry has a crop and a mask of the same size, at least 256 px", k == 0 and idx and len(good) == len(idx), f"{len(idx)} entries")

    f0 = files(); rc, k, t = run("run_body", "--dry-run")
    check("run_body dry run: no key read, nothing sent, nothing written", rc == 0 and k == 0 and stub.fal == 0 and files() == f0 and f"${len(idx) * 0.02:.2f}" in t)
    rc, k, t = run("run_body", "--cap", "0.10")
    check("run_body cap $0.10: stops after 5 billed calls, exit 2, one key read", rc == 2 and k == 1 and len(list((root / "raw").glob("*.json"))) == 5 and stub.fal == 6, f"{stub.fal} sent, one of them a refused 503")
    have = {p: p.stat().st_mtime_ns for p in (root / "raw").glob("*.json")}
    rc, k, t = run("run_body")
    check("run_body resume: only the missing pictures sent, one key read", rc == 0 and k == 1 and stub.fal == len(idx) + 1 and all(p.stat().st_mtime_ns == v for p, v in have.items()))
    check("run_body: every call carried crop and mask of the same size, mask only 0 and 255", len(stub.log) == len(idx) and all(stub.log))
    rc, k, t = run("run_body"); check("run_body when all is answered: no key read, nothing sent", rc == 0 and k == 0 and stub.fal == len(idx) + 1)
    gone = idx[0]["id"]; (root / "crops" / f"{gone}_mask.png").unlink(); rc, k, t = run("run_body")
    check("run_body refuses to send a picture without its mask", rc != 0 and k == 0 and "no mask" in t)

    needles = [x for s in (RF, FAL) for x in (s, base64.b64encode(s.encode()).decode())]
    hits = [str(p) for p in root.rglob("*") if p.is_file() and any(x.encode() in p.read_bytes() for x in needles)]
    check("neither key is in any file written, though the fake servers echoed them", not hits, ", ".join(hits))
    check("neither key is in any output", not any(x in "".join(texts) for x in needles))
    check("no request with a wrong or missing key, or to an unknown address; no blocked connection", stub.bad == 0 and "REHEARSAL: connection" not in "".join(texts))
    check("nothing under ronaldo/auto was changed", before == {p: p.stat().st_mtime_ns for p in HERE.rglob("*") if p.is_file()})
    print(f"\n{sum(res)}/{len(res)} checks passed; everything it made is in {w}")
    return 0 if all(res) else 1


if __name__ == "__main__":
    sys.exit(main())
