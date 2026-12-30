"""Which video files the hosted sandbox can open, with cv2 and with ffmpeg. The same few seconds as VP9 (as stored).   python -B decoders.py"""
import base64
import json
from video_block import HERE, piece, send

CODE = '''
def run(self, video):
    import base64, subprocess, tempfile, time, cv2, numpy as np
    out = {}
    f = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False); f.write(base64.b64decode(video)); f.close()
    out["bytes"] = len(base64.b64decode(video))
    for name, api in (("any", cv2.CAP_ANY), ("ffmpeg", cv2.CAP_FFMPEG)):
        c = cv2.VideoCapture(f.name, api); out["cv2 " + name] = [c.isOpened(), c.get(5), c.get(7), bool(c.read()[0])]; c.release()
    out["cv2 build"] = [l.strip() for l in cv2.getBuildInformation().splitlines() if any(k in l for k in ("FFMPEG", "avcodec", "GStreamer"))]
    t = time.time(); r = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-vf", "scale=64:36", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    out["ffmpeg program"] = [r.returncode, len(r.stdout) / (64 * 36 * 3), r.stderr[-300:].decode(), round(time.time() - t, 2)]
    try:
        import av; out["av"] = av.__version__
    except Exception as e: out["av"] = repr(e)[:100]
    return {"found": out}
'''
data, _ = piece(16, 24)
got = send.post("decoders", send.spec(CODE, ["video"], ["found"]), {"video": base64.b64encode(data).decode()})
(HERE / "out/decoders.json").write_text(json.dumps(got, indent=1)); print(json.dumps(got, indent=1))
