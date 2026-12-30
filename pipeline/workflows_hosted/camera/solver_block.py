"""The live chain's camera solver (pipeline/live/cam, learned kind) as one hosted Python block: the files travel in the block's own code.
The block writes them to a temporary folder and runs them in their own process, because one hosted container can serve several requests
at once and the solver keeps things in modules. No network of ours is in it: the keypoints are an input."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ["live/cam/%s.py" % n for n in "assign draw fast judge learned_solve lines paint shots solve".split()] + [
    "ronaldo/common.py", "ronaldo/solver.py", "ronaldo/pitch.json"] + ["pitchcam/%s.py" % n for n in "__init__ camera marks ptz template".split()]

HEAD = '''
import base64, hashlib, json, os, subprocess, sys, tempfile, time

RUN = """
import json, sys, time
t = time.time()
import cv2
sys.path.insert(0, sys.argv[1] + "/live/cam")
import solve
solve.warm()
u = time.time()
a = solve.solve("learned", cv2.imread(sys.argv[2] + "/picture.png"), json.load(open(sys.argv[2] + "/marks.json")))
print("ANSWER" + json.dumps(dict(a, import_s=round(u - t, 2), solve_s=round(time.time() - u, 2))))
"""


def files():
    d = os.path.join(tempfile.gettempdir(), "kick3d_solver_" + hashlib.sha1(json.dumps(FILES, sort_keys=True).encode()).hexdigest()[:12])
    if not os.path.isdir(d):
        new = tempfile.mkdtemp()
        for name, text in FILES.items():
            p = os.path.join(new, name); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(text)
        try: os.rename(new, d)
        except OSError: pass
    return d


def one(d, im, marks):
    import cv2
    with tempfile.TemporaryDirectory() as w:
        cv2.imwrite(w + "/picture.png", im); json.dump(marks, open(w + "/marks.json", "w"))
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        r = subprocess.run([sys.executable, "-B", "-c", RUN, d, w], capture_output=True, text=True, timeout=500, env=env, cwd=w)
    found = [l for l in r.stdout.splitlines() if l.startswith("ANSWER")]
    return json.loads(found[0][6:]) if found else {"accepted": False, "why": ["the solver's process failed: " + r.stderr[-600:]], "camera": None}


def run_text(self, picture, marks):
    """picture: base64 of a JPEG or PNG, as plain text, so that the service does not encode it again"""
    import cv2, numpy as np
    t = time.time()
    a = one(files(), cv2.imdecode(np.frombuffer(base64.b64decode(picture), np.uint8), 1), marks)
    return {"camera": dict(a, block_s=round(time.time() - t, 2))}


def run_image(self, image, marks):
    t = time.time()
    a = one(files(), image.numpy_image, marks)
    return {"camera": dict(a, block_s=round(time.time() - t, 2))}
'''


def code():
    import json
    texts = {f: (ROOT / f).read_text() for f in FILES}
    return "FILES = " + repr(texts) + "\n" + HEAD, sum(len(t) for t in texts.values())


if __name__ == "__main__":
    c, n = code(); print("solver files %d characters, block %d" % (n, len(c)))
