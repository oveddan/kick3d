"""Stub rehearsal of mark_model.py: the real ask.py helper is loaded, but read_key and call are replaced, so 1Password and the
network are never touched (PATH is also cut down so `op` cannot be found). Every run is a separate process.

  uv run -q python dataset/ronaldo_test/rehearse_model.py [--out DIR]      # default DIR: a throwaway folder in /tmp

Proves: (1) one key read per process, none when nothing is left; (2) the fake key appears in no output and no file, even when an
error reply echoes it; (3) the cost cap stops a run before it is exceeded; (4) a rerun skips finished pictures and only calls for
the rest; (5) answers are mapped back from the enlarged picture to crop pixels; (6) the prompt carries no by-eye marks.
Then runs compare.py on the stub answers into DIR/compare.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAKE = "sk-or-v1-REHEARSAL-FAKE-KEY-0123456789"
COST = 0.02


def _size(body):
    import base64, cv2, numpy as np
    url = body["messages"][0]["content"][1]["image_url"]["url"]
    return cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), 1).shape


body_w = lambda b: _size(b)[1]
body_h = lambda b: _size(b)[0]


def child(out, cap):
    os.environ["PATH"] = "/usr/bin:/bin"
    sys.path.insert(0, str(HERE))
    import mark_model as mm
    coco = json.load(open(HERE / "test/_annotations.coco.json"))
    eye = {im["file_name"]: a["keypoints"] for im, a in zip(coco["images"], coco["annotations"])}
    ask = mm.ask_module(); st = {"key": 0, "calls": 0, "prompts": set()}

    def read_key():
        st["key"] += 1; return FAKE
    rng = random.Random(len(os.listdir(out)) if os.path.isdir(out) else 0)

    def call(path, key=None, body=None):
        assert key == FAKE and path == "chat/completions"
        st["calls"] += 1
        text = body["messages"][0]["content"][0]["text"]
        import re
        st["prompts"].add(re.sub(r"\b(%d|%d)\b" % (body_w(body), body_h(body)), "N", text))  # the prompt with the picture size blanked
        url = body["messages"][0]["content"][1]["image_url"]["url"]
        import base64, cv2, numpy as np
        big = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), 1)
        # which picture is it? match on size against the enlarged files on disk
        name = st["current"]
        k = eye[name]; scale = big.shape[1] / cv2.imread(str(HERE / "test" / name)).shape[1]
        r = rng.random()
        if r < 0.08: return {"error": {"message": f"HTTP 401: bad key {key}"}}            # echoes the key: must be scrubbed
        if r < 0.12: return {"choices": [{"message": {"content": "sorry, no"}}], "usage": {"cost": COST}}
        js = {n: ({"x": k[3 * i] * scale + rng.gauss(0, 2), "y": k[3 * i + 1] * scale + rng.gauss(0, 2), "v": 2} if k[3 * i + 2] else
                  {"x": None, "y": None, "v": 0}) for i, n in enumerate(mm.J)}
        return {"choices": [{"message": {"content": "```json\n" + json.dumps({"joints": js}) + "\n```"}}], "usage": {"cost": COST}}
    ask.read_key, ask.call = read_key, call
    lines = []
    run = mm.Run(out=out, cap=cap, est=COST, ask=ask, log=lambda s: (lines.append(s), print(s)))
    orig = run.one
    run.one = lambda name: (st.__setitem__("current", name), orig(name))[1]
    ok = run.run()
    # no by-eye coordinate of this run's pictures appears as a number in any prompt
    nums = {str(int(round(v))) for a in coco["annotations"] for i, v in enumerate(a["keypoints"]) if i % 3 < 2 and v > 9}
    import re
    assert not any(set(re.findall(r"\d+", t)) & nums for t in st["prompts"]), "a by-eye number leaked into the prompt"
    print("CHILD " + json.dumps({"ok": ok, "key_reads": st["key"], "calls": st["calls"], "run_key_reads": run.key_reads,
                                 "distinct_prompts": len(st["prompts"]), "spent": round(run.spent(), 4), "missing": len(run.todo())}))


def run_child(out, cap):
    p = subprocess.run([sys.executable, __file__, "--child", str(out), str(cap)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    res = json.loads([l for l in p.stdout.splitlines() if l.startswith("CHILD ")][-1][6:])
    return res, p.stdout + p.stderr


def main():
    if "--child" in sys.argv:
        i = sys.argv.index("--child"); child(sys.argv[i + 1], float(sys.argv[i + 2])); return
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(tempfile.mkdtemp(prefix="ron_rehearsal_"))
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    n = len(list((HERE / "test").glob("*.jpg"))); logs = ""

    r1, t = run_child(out, 0.40); logs += t
    print(f"run 1 (cap $0.40): finished={r1['ok']} key reads={r1['key_reads']} calls={r1['calls']} spent=${r1['spent']} missing={r1['missing']}")
    assert not r1["ok"] and r1["key_reads"] == 1 and r1["spent"] <= 0.40 + 1e-9 and r1["missing"] > 0, "cap did not stop run 1"
    done1 = n - r1["missing"]

    r2, t = run_child(out, 5.0); logs += t
    print(f"run 2 (cap $5): finished={r2['ok']} key reads={r2['key_reads']} calls={r2['calls']} spent=${r2['spent']} missing={r2['missing']}")
    assert r2["key_reads"] == 1 and r2["calls"] >= r1["missing"] and r2["calls"] < n, "rerun did not skip finished pictures"
    while r2["missing"]:   # an answer unreadable three times stays missing by design; another process finishes it
        r2, t = run_child(out, 5.0); logs += t; assert r2["key_reads"] == 1

    r3, t = run_child(out, 5.0); logs += t
    print(f"run 3 (nothing left): key reads={r3['key_reads']} calls={r3['calls']}")
    assert r3["ok"] and r3["key_reads"] == 0 and r3["calls"] == 0

    # the fake key is nowhere: not in any output, not in any file
    assert FAKE not in logs, "fake key printed"
    for f in out.rglob("*"):
        if f.is_file(): assert FAKE.encode() not in f.read_bytes(), f"fake key written to {f}"
    scrubbed = sum("[key]" in f.read_text() for f in (out / "raw").glob("*.json"))
    print(f"fake key: absent from all output and {sum(1 for f in out.rglob('*') if f.is_file())} files; error replies that echoed it were saved scrubbed in {scrubbed} raw files (later overwritten when a retry succeeded)")

    # one prompt text for all pictures (apart from the picture size) and no by-eye numbers in it
    assert r1["distinct_prompts"] == 1 and r2["distinct_prompts"] <= 1
    sys.path.insert(0, str(HERE)); import mark_model as mm
    assert "{" not in mm.PROMPT.replace("{{", "").replace("}}", "").replace("{w}", "").replace("{h}", "")

    # mapping back to crop pixels: stub = by-eye + 2 px noise in the enlarged picture, so errors must be small
    coco = json.load(open(HERE / "test/_annotations.coco.json")); mk = json.load(open(out / "model_marks.json"))["images"]
    import numpy as np
    errs = []
    for im, a in zip(coco["images"], coco["annotations"]):
        k = np.array(a["keypoints"], float).reshape(-1, 3); sc = json.load(open(out / "raw" / (im["file_name"][:-4] + ".json")))["scale"]
        for i, nm in enumerate(mm.J):
            p = mk[im["file_name"]]["joints"][nm]
            if k[i, 2]: errs.append(np.hypot(p["x"] - k[i, 0], p["y"] - k[i, 1]) * sc)   # in enlarged-picture px, where the stub added 2 px noise
    assert len(mk) == n and max(errs) < 10, max(errs)
    print(f"mapping back: {len(errs)} joints, error in enlarged px median {np.median(errs):.2f}, max {max(errs):.2f} (stub noise sd 2 px)")
    p = subprocess.run([sys.executable, str(HERE / "compare.py"), "--model-file", str(out / "model_marks.json"), "--out", str(out / "compare")],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    print("compare.py on stub answers:", p.stdout.strip())
    print(f"REHEARSAL PASSED: one key read per process with work to do, none without; fake key in no output or file; "
          f"cap stopped run 1 at ${r1['spent']}; reruns skipped finished pictures ({done1} kept after run 1). Files: {out}")


if __name__ == "__main__":
    main()
