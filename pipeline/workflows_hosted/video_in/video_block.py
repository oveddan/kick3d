"""A video FILE into a hosted Workflow with what is allowed today: the file's bytes as a text input, decoded inside a custom Python block.
    KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/video_in/video_block.py [first second] [last second]
The piece is cut from the stored file without encoding it again. The block runs our cut finder on all its frames in one go (so nothing has to
be remembered between frames) and hands one frame on, as a picture, to our hosted ball detector."""
import base64
import io
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "camera"))
import send  # noqa: E402

send.HERE = HERE            # its calls are logged here
VIDEO = ROOT.parent / "video/Nt8198a0acA/source.f616.mp4"
MODEL = "3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1"


def piece(t0, t1):
    """-> (bytes of an mp4 from the key frame at or before t0 to t1, its first frame's number)"""
    out = io.BytesIO()
    with av.open(str(VIDEO)) as a, av.open(out, "w", format="mp4") as b:
        s = a.streams.video[0]
        d = b.add_stream_from_template(s)
        a.seek(int(t0 / s.time_base), stream=s)
        first = None
        for p in a.demux(s):
            if p.dts is None or float(p.pts * s.time_base) >= t1:
                continue
            first = p.pts if first is None else first
            p.pts, p.dts, p.stream = p.pts - first, p.dts - first, d
            b.mux(p)
        n = round(float(first * s.time_base * s.average_rate))
    return out.getvalue(), n         # only after the file is closed: before that it has no index and nothing can open it


BLOCK = '''
def run_video(self, tick, video, want, first_frame):
    import base64, os, tempfile, time
    from types import SimpleNamespace as NS
    t = time.time(); f = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False); f.write(base64.b64decode(video)); f.close()
    c = cv2.VideoCapture(f.name); fps = c.get(cv2.CAP_PROP_FPS); small, kept, n = [], None, 0
    while True:
        ok, im = c.read()
        if not ok: break
        if n + first_frame == want: kept = im.copy()
        small.append(cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA)); n += 1
    c.release(); os.unlink(f.name); u = time.time()
    frames = [NS(numpy_image=x, video_metadata=NS(fps=fps)) for x in small]
    r = run_cut_chunk(None, [frames], first_frame=first_frame, core_start=first_frame)
    facts = dict(frames=n, fps=fps, size=None if kept is None else list(kept.shape), decode_s=round(u - t, 2), cuts_s=round(time.time() - u, 2), shots=r["shots"])
    picture = WorkflowImageData(parent_metadata=ImageParentMetadata(parent_id="frame"), numpy_image=kept)
    return {"facts": facts, "picture": picture}
'''


def definition():
    code = "\n\n\n".join(p.read_text() for p in (ROOT / "workflow/cuts/cut_common.py", ROOT / "cuts_cloud/cut_chunk.py")) + BLOCK
    one = {"type": "DynamicInputDefinition", "selector_types": ["input_parameter"]}
    return {"version": "1.0", "inputs": [{"type": "WorkflowImage", "name": "tick"}] + [{"type": "WorkflowParameter", "name": n} for n in ("video", "want", "first_frame")],
            "dynamic_blocks_definitions": [{"type": "DynamicBlockDefinition",
                "manifest": {"type": "ManifestDescription", "block_type": "ReadVideo", "description": "Decodes a video, finds its cuts, hands on one frame.",
                             "inputs": {"tick": {"type": "DynamicInputDefinition", "selector_types": ["input_image"]}, "video": one, "want": one, "first_frame": one},
                             "outputs": {"facts": {"type": "DynamicOutputDefinition", "kind": ["dictionary"]}, "picture": {"type": "DynamicOutputDefinition", "kind": ["image"]}}},
                "code": {"type": "PythonCode", "run_function_code": code, "run_function_name": "run_video",
                         "imports": ["import cv2", "import numpy as np", "from roboflow_workflows.execution_engine.entities.base import WorkflowImageData, ImageParentMetadata"]}}],
            "steps": [{"type": "ReadVideo", "name": "read", "tick": "$inputs.tick", "video": "$inputs.video", "want": "$inputs.want", "first_frame": "$inputs.first_frame"},
                      {"type": "roboflow_core/roboflow_object_detection_model@v3", "name": "ball", "images": "$steps.read.picture", "model_id": MODEL, "confidence_mode": "custom", "custom_confidence": 0.3}],
            "outputs": [{"type": "JsonField", "name": "facts", "selector": "$steps.read.facts"}, {"type": "JsonField", "name": "picture", "selector": "$steps.read.picture"},
                        {"type": "JsonField", "name": "ball", "selector": "$steps.ball.predictions"}]}


if __name__ == "__main__":
    t0, t1 = [float(x) for x in sys.argv[1:3]] if len(sys.argv) > 2 else (16, 24)
    want = int(sys.argv[3]) if len(sys.argv) > 3 else 431
    data, first = piece(t0, t1)
    print("piece: %.1f MB, first frame %d" % (len(data) / 1e6, first), flush=True)
    tick = base64.b64encode(cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()).decode()
    s, a, t = send.post("video %g to %g s" % (t0, t1), definition(), {"tick": {"type": "base64", "value": tick}, "video": base64.b64encode(data).decode(), "want": want, "first_frame": first})
    row = {"from_s": t0, "to_s": t1, "piece_mb": round(len(data) / 1e6, 2), "first_frame": first, "status": s, "request_s": t}
    if s == 200:
        got = cv2.imdecode(np.frombuffer(base64.b64decode(a["picture"]["value"]), np.uint8), 1)
        cap = cv2.VideoCapture(str(VIDEO)); cap.set(cv2.CAP_PROP_POS_FRAMES, want); ok, own = cap.read()
        row.update(a["facts"], frame_asked=want, difference_from_our_own_reading=round(float(np.abs(got.astype(float) - own).mean()), 2),
                   ball=[{k: p[k] for k in ("x", "y", "width", "confidence")} for p in a["ball"]["predictions"]])
    else:
        row["answer"] = a[:1500]
    f = HERE / "out/video_block.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps(rows + [row], indent=1))
    print(json.dumps(row, indent=1))
