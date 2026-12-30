"""Video in, shots out, with the decision made by a Roboflow Workflow (cut_chunk.json).

    pipeline/workflow/.venv/bin/python -B pipeline/cuts_cloud/run_cloud.py VIDEO --local            # open-source engine in this process, no key
    pipeline/workflow/.venv/bin/python -B pipeline/cuts_cloud/run_cloud.py VIDEO --sandbox          # same, but images pass through the engine's own
                                                                                  # code for Roboflow's hosted Python sandbox
    KICK3D_KEYHELPER=http://127.0.0.1:8799 pipeline/workflow/.venv/bin/python -B pipeline/cuts_cloud/run_cloud.py VIDEO   # hosted (costs credits)

This client only decodes and shrinks the frames, sends them in overlapping runs, and drops cuts that follow another by
less than min_shot_seconds. All modes build the same request. --out writes the transitions in the format of pipeline/step1/bench/pred.
"""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
URL = "https://serverless.roboflow.com/workflows/run"      # runs a Workflow sent in the request; nothing is saved in the workspace
CHUNK, MIN_SHOT_SECONDS, SPAN_SECONDS, FLASH_SECONDS = 500, 0.2, 0.1, 0.1


def frames_for(seconds, fps, floor=2):      # as in pipeline/workflow/cuts/cut_common.py
    return max(floor, int(round(seconds * (fps or 25.0))))


def read_small(video, size, expected=None):
    """-> (fps, encoded bytes per frame). size "64x36" (all the detector looks at) or a width such as "320"."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps, out = cap.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        width = 320 if size == "64x36" else int(size)
        f = cv2.resize(f, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)      # 320 first, as the scored detector does
        if size == "64x36":
            f = cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA)
            out.append(cv2.imencode(".png", f)[1].tobytes())
        else:      # PNG would be about 100 KB a frame
            out.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
    if not out or (expected and len(out) != expected):
        raise RuntimeError(f"{video}: decoded {len(out)} frames, expected {expected}")
    return fps, out


def requests_for(pngs, fps, chunk=CHUNK, offset=0):
    """Overlapping runs of frames as Workflow inputs. The overlap is what the dissolve and flash tests look at.
    offset (0 < offset < chunk) shortens the first run so every later boundary moves; used by test_boundaries.py."""
    n = len(pngs)
    pad = max(2 * frames_for(SPAN_SECONDS, fps, 3) + 2, 2 * frames_for(FLASH_SECONDS, fps) + 2)
    starts = [0, *range(offset or chunk, n, chunk)]
    for a, b in zip(starts, starts[1:] + [n]):
        lo = max(a - pad, 0)
        yield {"image": [{"type": "base64", "value": base64.b64encode(p).decode()} for p in pngs[lo:min(b + pad, n)]],
               "first_frame": lo, "core_start": a, "core_end": b, "fps": fps}


def merge(found, fps):
    """The minimum shot length, across runs (same rule and order as find_shots)."""
    keep, last = [], 0
    for i, kind in sorted(map(tuple, found)):
        if i - last >= frames_for(MIN_SHOT_SECONDS, fps, 3):
            keep.append({"first": i, "last": i, "type": kind, "score": None})
            last = i
    return keep


def hosted(spec):
    sys.path.insert(0, str(ROOT.parent / "tools/keyhelper"))
    import client
    if not client.available("roboflow"):
        sys.exit("start the key helper and set KICK3D_KEYHELPER")

    def run(inputs):
        body = json.dumps({"specification": spec, "inputs": inputs}).encode()
        status, _, data = client.request("POST", URL, {"Content-Type": "application/json"}, body, 120)
        if status != 200:
            raise RuntimeError(f"Roboflow answered {status}: {data[:600].decode('utf8', 'replace')}")
        return json.loads(data)["outputs"]
    return run


def local(spec, sandbox=False):
    os.environ["ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS"] = "True"
    if sandbox:
        import sandbox_like_hosted
        sandbox_like_hosted.install()
    from roboflow_workflows.execution_engine.core import ExecutionEngine

    def run(inputs):      # a new engine per request, as the HTTP server does
        engine = ExecutionEngine.init(workflow_definition=json.loads(json.dumps(spec)), init_parameters={}, max_concurrent_steps=1)
        before = sandbox_like_hosted.CALLS if sandbox else 0
        rows = engine.run(runtime_parameters=dict(inputs), serialize_results=True)  # a copy: the engine rewrites it
        if sandbox and sandbox_like_hosted.CALLS == before:
            raise RuntimeError("the sandbox imitation was not used")
        return rows
    return run


def detect(video, run, size="64x36", chunk=CHUNK, expected=None):
    t0 = time.time()
    fps, pngs = read_small(video, size, expected)
    t1, found, scores, sent, slowest = time.time(), [], [], 0, 0.0
    for inputs in requests_for(pngs, fps, chunk):
        t = time.time()
        rows = run(inputs)
        if len(rows) != 1 or rows[0]["n_frames"] != len(inputs["image"]):
            raise RuntimeError("the Workflow did not see the whole run of frames")
        found += rows[0]["candidates"]
        scores += rows[0]["change_scores"]
        sent += sum(len(i["value"]) for i in inputs["image"])
        slowest = max(slowest, time.time() - t)
    if len(scores) != len(pngs):
        raise RuntimeError(f"{len(scores)} scores for {len(pngs)} frames")
    return merge(found, fps), {"frames": len(pngs), "fps": fps, "requests": -(-len(pngs) // chunk), "sent_mb": round(sent / 1e6, 1),
                               "decode_seconds": round(t1 - t0, 1), "workflow_seconds": round(time.time() - t1, 1),
                               "slowest_request_seconds": round(slowest, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--sandbox", action="store_true")
    ap.add_argument("--size", default="64x36", help='"64x36" or a width in pixels')
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    spec = json.loads((HERE / "cut_chunk.json").read_text())
    run = local(spec, a.sandbox) if a.local or a.sandbox else hosted(spec)
    transitions, about = detect(a.video, run, a.size, a.chunk)
    print(about)
    starts = [0] + [t["first"] for t in transitions]
    for i, s in enumerate(starts):
        print(f"shot {i + 1}: frames {s}-{(starts + [about['frames']])[i + 1] - 1}", "" if i == 0 else transitions[i - 1]["type"])
    if a.out:
        a.out.write_text("[\n" + ",\n".join(json.dumps(t) for t in transitions) + "\n]\n")


if __name__ == "__main__":
    main()
