"""Rehearsal of seg_mask.py with a stub 'Roboflow' server on 127.0.0.1 and a FAKE key. No 1Password, no real network, no money.

  uv run -q python experiments/body/baseline/sam3d/rehearse_seg.py [--work DIR]      # default DIR: a throwaway folder in the system's temporary folder

The stub imitates the SAM 3 answer shape read from the local inference install: concept_segment -> prompt_results[].predictions[]
{masks: [polygon], confidence}; visual_segment -> predictions[]. For each crop it returns a HIGH-confidence decoy person away from the
hip point and a lower-confidence person around it, so a pass proves the choice is by the point and not by confidence.
"""
import argparse, base64, hashlib, http.server, json, shutil, subprocess, sys, tempfile, threading
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import seg_mask as S  # noqa: E402

FAKE = "test-key-not-real"
ECHO_ID, NOHIT_ID = "live_+000", "live_+016"      # first request for ECHO_ID gets a 503 that echoes the key; NOHIT_ID has no person at the point


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class Stub:
    def __init__(self, idx, out):
        ref, views = C.load_reference(), C.load_views()
        self.meta = {}
        for e in idx["entries"]:
            self.meta[hashlib.sha1((out / "crops" / f"{e['id']}.jpg").read_bytes()).hexdigest()] = (e, S.prompt_point(e, ref, views))
        self.reqs, self.bad_auth, self.paths, self.echoed, self.truth = 0, 0, [], set(), {}

    def serve(self):
        stub = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def send(self, code, obj):
                b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                q = self.path.partition("?")[2]
                if self.headers.get("Authorization") != f"Bearer {FAKE}" or q:   # key must be in the header only, never in the URL
                    stub.bad_auth += 1; return self.send(401, {"detail": "bad key"})
                stub.paths.append(self.path.partition("?")[0])
                e, pt = stub.meta[hashlib.sha1(base64.b64decode(body["image"]["value"])).hexdigest()]
                if e["id"] == ECHO_ID and ECHO_ID not in stub.echoed:
                    stub.echoed.add(ECHO_ID)
                    return self.send(503, {"error": f"upstream hiccup for {self.path} with {self.headers.get('Authorization')}"})
                stub.reqs += 1
                W, H_ = e["sent"]; x, y = pt
                person = rect(x - 30, y - 60, x + 30, y + 60)            # him: around the hip point, lower confidence
                decoy = rect(2, 2, 60, H_ - 3)                           # another player at the far left, higher confidence
                if e["id"] == NOHIT_ID: person = rect(W - 40, H_ - 40, W - 5, H_ - 5)    # nobody at the point, and not near it
                stub.truth[e["id"]] = {"him": person, "point": [x, y], "decoy": decoy}
                if self.path.startswith("/sam3/concept_segment"):
                    assert body["prompts"] == [{"type": "text", "text": "soccer player"}] and body["format"] == "polygon" and body["model_id"] == "sam3/sam3_final"
                    return self.send(200, {"prompt_results": [{"prompt_index": 0, "echo": {"prompt_index": 0, "type": "text", "text": "soccer player"},
                        "predictions": [{"masks": [decoy], "confidence": 0.95, "format": "polygon"}, {"masks": [person], "confidence": 0.70, "format": "polygon"}]}], "time": 0.1})
                assert self.path.startswith("/sam3/visual_segment") and body["prompts"]["prompts"][0]["points"][0]["positive"] is True
                self.send(200, {"predictions": [{"masks": [person], "confidence": 0.8, "format": "polygon"}], "time": 0.1})
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


DRIVER = '''
import sys
sys.path.insert(0, {here!r})
import seg_mask as s
reads = [0]
def fake_read_key():
    if s._KEY is None:
        reads[0] += 1
        s._KEY = {fake!r}
    return s._KEY
s.read_key = fake_read_key
code = s.main(sys.argv[1:])
open({counter!r}, "w").write(str(reads[0]))
sys.exit(code)
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "kick3d_seg_rehearsal")); a = ap.parse_args()
    work = Path(a.work); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    counter = work / "reads.txt"; drv = work / "driver.py"; drv.write_text(DRIVER.format(here=str(HERE), fake=FAKE, counter=str(counter)))
    checks = []
    def check(name, ok, detail=""):
        checks.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    log = []
    def run(args, out):
        if counter.exists(): counter.unlink()
        p = subprocess.run([sys.executable, str(drv), str(out), "--host", stub.base] + args, capture_output=True, text=True, env={"PATH": "/nonexistent", "HOME": str(work)})
        log.append(p.stdout + p.stderr)
        return p.returncode, (int(counter.read_text()) if counter.exists() else 0), p.stdout + p.stderr

    out = work / "out"
    subprocess.run([sys.executable, str(HERE / "run_sam3d.py"), "--view", "live", "--offsets=-5,0,6,16", "--out", str(out), "--dry-run"], check=True, capture_output=True)
    idx = json.loads((out / "index.json").read_text()); ents = idx["entries"]
    stub = Stub(idx, out); stub.serve()
    pre = sorted(p.name for p in out.rglob("*"))
    # 1 dry run
    rc, reads, txt = run(["--dry-run"], out)
    check("dry run: exit 0, no key read, no request, nothing written, host printed", rc == 0 and reads == 0 and stub.reqs == 0 and sorted(p.name for p in out.rglob("*")) == pre and "will contact: 127.0.0.1" in txt, txt.strip().splitlines()[1][:90])
    # 2 the real (stub) run, concept mode
    rc, reads, txt = run([], out)
    check("one key read for the whole process (4 crops, one retried after a 503)", reads == 1 and stub.reqs == 4 and "will contact: 127.0.0.1" in txt, f"reads={reads} accepted={stub.reqs}")
    ok_ids = [e["id"] for e in ents if e["id"] != NOHIT_ID]
    check("exit 1 and a clear message when nobody is at the point; that crop gets no mask file", rc == 1 and not (out / "crops" / f"{NOHIT_ID}_mask.png").exists() and "none is him" in txt and "NO mask written" in txt)
    sizes, inside, area_ok, decoy_off = [], [], [], []
    for e in ents:
        if e["id"] == NOHIT_ID: continue
        m = cv2.imread(str(out / "crops" / f"{e['id']}_mask.png"), cv2.IMREAD_UNCHANGED); t = stub.truth[e["id"]]; W, H = e["sent"]
        sizes.append(m is not None and m.shape == (H, W) and set(np.unique(m)) <= {0, 255})
        x, y = int(round(t["point"][0])), int(round(t["point"][1])); inside.append(m[y, x] == 255)
        want = np.zeros((H, W), np.uint8); cv2.fillPoly(want, [np.array(t["him"]).round().astype(np.int32)], 255)
        area_ok.append((m != want).mean() < 0.001); decoy_off.append(m[H // 2, 10] == 0)
    check("masks are the crop's pixel size, binary 0/255", all(sizes) and len(sizes) == 3)
    check("chosen instance contains the hip point although a higher-confidence decoy exists", all(inside) and all(decoy_off) and all(area_ok))
    check("preview sheet and report written", (out / "segmask_preview.jpg").exists() and (out / "segmask_report.json").exists() and
          all(json.loads((out / "segmask_report.json").read_text())[i]["ok"] for i in ok_ids))
    check("endpoint and request shape as read from the install (concept_segment, key in query + Bearer, text prompt)", set(stub.paths) == {"/sam3/concept_segment"} and stub.bad_auth == 0, f"bad_auth={stub.bad_auth}")
    # 3 rerun skips finished, no new key read needed until a request is due
    before = stub.reqs
    rc, reads, txt = run([], out)
    check("rerun: finished crops skipped, only the failed one retried", stub.reqs == before + 1 and txt.count("already done") == 3 and reads == 1, f"reads={reads}")
    # 4 point mode
    out2 = work / "out_point"; shutil.copytree(out, out2); [f.unlink() for f in (out2 / "crops").glob("*_mask.png")]; (out2 / "segmask_report.json").unlink()
    rc, reads, txt = run(["--mode", "point"], out2)
    check("point mode uses /sam3/visual_segment with one positive point and writes masks", "/sam3/visual_segment" in stub.paths and len(list((out2 / "crops").glob("*_mask.png"))) == 3 and reads == 1)
    # 5 the fake key is nowhere
    needles = [FAKE, base64.b64encode(FAKE.encode()).decode()]
    hits = [str(p.relative_to(work)) for p in work.rglob("*") if p.is_file() and p != drv and any(n.encode() in p.read_bytes() for n in needles)]
    check("fake key in no saved file (masks, report, sheet, index)", not hits, ", ".join(hits))
    check("fake key in no stdout/stderr, even after the 503 that echoed the Authorization header", not any(n in "".join(log) for n in needles) and ECHO_ID in stub.echoed)
    check("no existing mask from body_mask.py was touched (fresh folder has none before the run)", not any(n.endswith("_mask.png") for n in pre))
    print(f"\n{sum(checks)}/{len(checks)} checks passed; artifacts in {work}")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
