"""Rehearse upload.py and evaluate.py with the real SDK against a made-up Roboflow on 127.0.0.1 that also plays the key helper. No key, no network, no cost.

    uv run python dry_run.py

It says nothing about how Roboflow behaves; it shows that the scripts run through, stop where they should, and name each made-up outcome correctly.
"""
import http.server
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np

from shared import DATA, HERE, NAMES, SPLITS, load

EVAL = {i["file_name"]: a for d in [load(DATA / "eval/_annotations.coco.json")] for i, a in zip(d["images"], d["annotations"])}


class Fake:
    """One made-up workspace. outcome: skipped, absent, place. loses_v0: the import turns v=0 into a placed point."""

    def __init__(self, outcome, loses_v0=False):
        self.outcome, self.loses_v0, self.projects, self.changes, self.lock = outcome, loses_v0, {}, [], threading.Lock()
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def go(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with fake.lock: code, out = fake.answer(self.command, self.path, self.headers, body)
                data = out if isinstance(out, bytes) else json.dumps(out).encode()
                self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_DELETE = go

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def project(self, s):
        p = self.projects[s]
        return dict(id="fake-ws/" + s, name=p["name"], type="keypoint-detection", public=False, annotation="player", classes={}, colors={}, created=0, updated=0, images=p["images"], splits={}, unannotated=0)

    def answer(self, method, target, headers, body):
        path = urllib.parse.urlsplit(target).path
        if path == "/status": return 200, {"keyhelper": 1, "services": {"roboflow": {"available": True}}}
        if m := re.fullmatch(r"/signed/([\w-]+)", path):
            if method == "GET": return 200, self.export(m[1])
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                p = self.projects[m[1]]; new = {s: json.loads(z.read(s + "/_annotations.coco.json")) for s in SPLITS if s + "/_annotations.coco.json" in z.namelist()}; assert not set(new) & set(p["coco"]); p["coco"].update(new); p["new"] = sum(n.endswith(".jpg") for n in z.namelist()); p["images"] += p["new"]
            return 200, {}
        assert headers.get("X-Keyhelper") == "1", target
        path = re.sub(r"^/sdk/[a-z]+\.roboflow\.com", "", path)
        if method == "POST" and path != "/" and "/unlabelled-exp" != path[:15]: self.changes.append(path)
        if path == "/": return 200, {"workspace": "fake-ws"}
        if path == "/fake-ws": return 200, {"workspace": {"name": "3D Sports", "url": "fake-ws", "projects": [self.project(s) for s in self.projects]}}
        if path == "/fake-ws/projects":
            q = json.loads(body); assert q["license"] == "Private" and q["type"] == "keypoint-detection"
            s = q["name"] + "-x1y2z"; self.projects[s] = dict(name=q["name"], images=0, runs=[], coco={}, versions=[]); return 200, self.project(s)
        if path.startswith("/fake-ws/upload/zip/"):
            n = self.projects[path.rsplit("/", 1)[1]]["new"]; return 200, {"status": "completed", "result": {"uploaded": n, "annotated": n, "duplicates": 0}}
        if m := re.fullmatch(r"/fake-ws/(unlabelled-exp-([ab](?:-half)?)-x1y2z)-\d+-rfdetr-keypoint-preview-t\d", path): return 200, self.predict(m[2], re.search(rb'filename="([^"]+)"', body)[1].decode())
        s, _, rest = path[len("/fake-ws/"):].partition("/"); p = self.projects[s]; number, _, tail = rest.partition("/")
        if number.isdigit(): v = p["versions"][int(number) - 1]; rest = "1" + ("/" + tail if tail else "")
        if rest == "": return 200, {"project": self.project(s), "versions": []}
        if rest == "upload/zip": assert json.loads(body)["annotationOverwrite"] is False; return 200, {"taskId": s, "signedUrl": "%s/signed/%s" % (self.url, s)}
        if rest == "generate": 
            counts = {k: len(v["images"]) for k, v in p["coco"].items()}; p["versions"].append(dict(id="fake-ws/%s/%d" % (s, len(p["versions"]) + 1), images=sum(counts.values()), splits=counts, generating=False, progress=1, created=0, exports=[], **json.loads(body)))
            return 200, {"message": "ok", "version": len(p["versions"])}
        if rest == "1": return 200, {"version": v}
        if rest == "1/coco": return 200, {"export": {"link": "%s/signed/%s" % (self.url, s)}}
        if rest == "1/v2/trainings/recipe":
            if "modelType=rfdetr-keypoint-preview" not in target: return 404, {"error": {"code": "invalid_model_type", "availableModelTypes": ["made-up"]}}
            return 200, {"template": {"hyperparameters": {}, "source_version": {"dataset_id": s}}}
        if rest == "1/v2/trainings/get": return 200, {"trainingId": "r", "status": "finished", "end": 1, "models": [{"modelId": "fake-ws/%s-%s-rfdetr-keypoint-preview-t%s" % (s, number, re.search(r"trainingId=r(\d)", target)[1])}]}
        if rest == "1/v2/trainings":
            if method == "POST" and v["splits"].get("test", 0) < 2: return 400, {"error": "insufficient_split_images"}
            if method == "POST": p["runs"].append(dict(json.loads(body), id="r%d" % (len(p["runs"]) + 1))); return 200, {"trainingId": p["runs"][-1]["id"], "status": "queued"}
            return 200, {"trainings": p["runs"]}
        return 404, {"error": path}

    def export(self, s):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            for split, d in self.projects[s]["coco"].items():
                d = json.loads(json.dumps(d))
                for im, a in zip(d["images"], d["annotations"]):
                    k = a["keypoints"]
                    for i in range(16):
                        k[3 * i] *= 576 / im["width"]; k[3 * i + 1] *= 576 / im["height"]
                        if self.loses_v0 and not k[3 * i + 2]: k[3 * i + 2] = 1
                    im.update(width=576, height=576, file_name=im["file_name"].replace(".jpg", "_jpg.rf.abc123.jpg"))
                z.writestr(split + "/_annotations.coco.json", json.dumps(d))
        return out.getvalue()

    def predict(self, w, name):
        a = EVAL[name]; r = np.random.default_rng([len(name), sum(name.encode()), ord(w[-1])]); x, y, bw, bh = a["bbox"]; kp = []
        for j, n in enumerate(NAMES):
            px, py, v = a["keypoints"][3 * j:3 * j + 3]; c = r.uniform(.88, .99); px, py = (px, py) if v else (x + bw / 2, y + bh / 2); px += r.normal(0, 2); py += r.normal(0, 2)
            if w == "b" and n == "head":
                if self.outcome == "absent": c = r.uniform(.2, .6)
                if self.outcome == "place": px, py = 0, 0
            kp.append({"class": n, "x": px, "y": py, "confidence": c})
        return {"predictions": [dict(x=x + bw / 2, y=y + bh / 2, width=bw, height=bh, confidence=.9, **{"class": "player"}, keypoints=kp)]}


def main():
    done = []

    def check(name, ok, text=""):
        done.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + ("" if ok else "\n" + text[-1500:]), flush=True)

    for outcome, loses in (("absent", False), ("skipped", False), ("place", False), ("absent", True)):
        fake = Fake(outcome, loses)
        with tempfile.TemporaryDirectory(prefix="exp-dry-run-") as tmp:
            env = dict(os.environ, KICK3D_KEYHELPER=fake.url, EXP_RUNS=tmp, PYTHONDONTWRITEBYTECODE="1")

            def run(*args):
                p = subprocess.run([sys.executable, str(HERE / args[0]), *args[1:]], env=env, capture_output=True, text=True, timeout=300); return p.returncode, p.stdout + p.stderr

            if outcome == "absent" and not loses:
                for step in ("whoami", "upload", "generate"): check(step + " without --go changes nothing", run("upload.py", step)[0] == 0 and not fake.changes, str(fake.changes))
                rc, t = run("upload.py", "train", "--go"); check("train --go before verify is refused", rc == 1 and "not verified" in t and not fake.changes, t)
            for step in ("upload", "generate"): rc, t = run("upload.py", step, "--go"); check("%s/%s: %s --go" % (outcome, "loses v=0" if loses else "keeps v=0", step), rc == 0, t)
            if outcome == "skipped":        # as it happened: version 1 was made before there was a test split
                for s, p in fake.projects.items(): p["images"] -= len(p["coco"].pop("test")["images"]); p["versions"][0]["splits"].pop("test")
                (Path(tmp) / "state.json").write_text(json.dumps({w: {"project": next(s for s in fake.projects if "-%s-" % w in s), "uploaded": True, "version": "1", "verified": "1"} for w in "ab"}))
                rc, t = run("upload.py", "upload", "--go"); check("only the missing test split is added", rc == 0 and all(p["new"] == 13 and p["images"] == 156 for p in fake.projects.values()), t)
                rc, t = run("upload.py", "generate", "--go"); check("a second version is made", rc == 0 and all(len(p["versions"]) == 2 for p in fake.projects.values()), t)
                rc, t = run("upload.py", "train", "--go"); check("train --go wants the new version verified", rc == 1 and "not verified" in t, t)
            n = len(fake.changes); rc, t = run("upload.py", "upload", "--go"); check("a second upload --go does nothing", rc == 0 and len(fake.changes) == n, t)
            rc, t = run("upload.py", "verify")
            if loses:
                check("verify catches an import that does not keep v=0", rc == 1 and "NOT AS SENT" in t, t); run("upload.py", "recipe")
                rc, t = run("upload.py", "train", "--go"); check("... and train --go is then refused", rc == 1 and not any(p["runs"] for p in fake.projects.values()), t); continue
            check("verify passes when labels come back as sent", rc == 0, t)
            if outcome == "absent":
                rc, t = run("upload.py", "recipe", "--model-type", "nonsense"); check("recipe with a wrong type shows the valid ones", rc == 1 and "availableModelTypes" in t, t)
            check("recipe", run("upload.py", "recipe")[0] == 0)
            rc, t = run("upload.py", "train"); check("train without --go starts nothing", rc == 0 and "would START" in t and not any(p["runs"] for p in fake.projects.values()), t)
            rc, t = run("upload.py", "train", "--go"); runs = [p["runs"] for p in fake.projects.values()]; check("train --go starts one training each, same settings", rc == 0 and len(runs) == 2 and runs[0] == runs[1] and len(runs[0]) == 1, t)
            rc, t = run("upload.py", "train2"); check("train2 without --go starts nothing", rc == 0 and "would START" in t and all(len(p["runs"]) == 1 for p in fake.projects.values()), t)
            for _ in 1, 2: rc, t = run("upload.py", "train2", "--go")
            runs = [p["runs"] for p in fake.projects.values()]; check("train2 --go, twice, starts one second training each, early stopping off", rc == 0 and all(len(r) == 2 and r[1]["trainRecipe"]["hyperparameters"] == {"early_stopping": False, "epochs": 50} for r in runs), t)
            rc, t = run("upload.py", "status"); check("status names both pairs", rc == 0 and t.count("pair 1 r1") == 2 and t.count("pair 2 r2") == 2, t)
            rc, t = run("evaluate.py", "predict", "--pair", "2", "--go"); check("predict asks the second pair's models", rc == 0 and t.count("-t2 ") == 2, t)
            rc, t = run("evaluate.py", "score", "--pair", "2"); want = {"absent": "taught absent", "skipped": "skipped", "place": "taught a wrong place"}[outcome]
            check("score calls the made-up '%s' outcome: %s" % (outcome, want), rc == 0 and "OVERALL: " + want in t, t)
            if outcome == "absent":
                print(t)
                for step in ("upload", "generate"): rc, t = run("upload.py", step, "--go", "--set", "c"); check("set C: %s --go" % step, rc == 0, t)
                rc, t = run("upload.py", "train2", "--go", "--set", "c"); check("set C: train2 before verify is refused", rc == 1 and "not verified" in t, t)
                rc, t = run("upload.py", "verify", "--set", "c"); check("set C: verify", rc == 0 and "c OK" in t, t)
                for _ in 1, 2: rc, t = run("upload.py", "train2", "--go", "--set", "c")
                r = {s: p["runs"] for s, p in fake.projects.items()}; h = r["unlabelled-exp-a-half-x1y2z"]
                check("set C: train2 starts one training with A's recipe", rc == 0 and len(h) == 1 and h[0]["trainRecipe"]["hyperparameters"] == {"early_stopping": False, "epochs": 50} and [len(v) for v in r.values()] == [2, 2, 1], t)
                st = load(Path(tmp) / "state.json"); check("set C: the state of A and B is kept", st["a"]["training2"] == "r2" and st["c"]["project"] == "unlabelled-exp-a-half-x1y2z")
                rc, t = run("evaluate.py", "predict", "--set", "c", "--go"); check("set C: predict", rc == 0, t)
                rc, t = run("evaluate.py", "three"); check("three-way: C unlike B, C like A", rc == 0 and t.count("'taught absent'") == 4 and t.count("'confidence': 'alike'") == 2, t); print(t)
    print("%d/%d passed" % (sum(done), len(done))); return 0 if all(done) else 1


if __name__ == "__main__":
    sys.exit(main())
