"""Reading the video: one fast pass over every frame (fingerprints for the cut finder) and exact random access by frame number."""
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "workflow" / "cuts"))
from cut_common import fingerprint  # noqa: E402


class Video:
    """Frame numbers are 0-based decode order. `scan` must run before `grab`: it learns each frame's time stamp."""

    def __init__(self, path):
        self.path, self.pts, self.lock = str(path), [], threading.Lock()
        with av.open(self.path) as c:
            s = c.streams.video[0]
            self.fps = float(s.average_rate or s.guessed_rate or 25)
            self.expected = s.frames
            self.size = (s.codec_context.width, s.codec_context.height)

    def scan(self, workers=8, step=300):
        """Yields (hists, greys) of everything read so far, every `step` frames and at the end."""
        def one(frame):
            f = frame.to_ndarray(format="bgr24")
            h, w = f.shape[:2]
            return fingerprint(cv2.resize(f, (320, round(h * 320 / w)), interpolation=cv2.INTER_AREA))

        hist, grey, waiting = [], [], deque()
        with ThreadPoolExecutor(workers) as pool, av.open(self.path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for frame in c.decode(s):
                self.pts.append(frame.pts)
                waiting.append(pool.submit(one, frame))
                while len(waiting) > 4 * workers or (waiting and waiting[0].done()):
                    a, b = waiting.popleft().result()
                    hist.append(a)
                    grey.append(b)
                    if len(hist) % step == 0:
                        yield np.array(hist), np.array(grey)
            for w in waiting:
                a, b = w.result()
                hist.append(a)
                grey.append(b)
        if self.expected and len(hist) < self.expected:
            raise RuntimeError("decoding stopped after %d of %d frames" % (len(hist), self.expected))
        yield np.array(hist), np.array(grey)

    def grab(self, wanted, width=None):
        """{frame number: picture}, shrunk to `width` if given. One seek, then sequential decode."""
        wanted = sorted(set(wanted))
        index = {self.pts[i]: i for i in range(wanted[0], wanted[-1] + 1)}
        need, out = set(wanted), {}
        with av.open(self.path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            c.seek(self.pts[wanted[0]], stream=s, backward=True, any_frame=False)
            for frame in c.decode(s):
                i = index.get(frame.pts)
                if i in need:
                    f = frame.to_ndarray(format="bgr24")
                    out[i] = f if not width else cv2.resize(f, (width, round(f.shape[0] * width / f.shape[1])), interpolation=cv2.INTER_AREA)
                    if len(out) == len(need):
                        break
        if len(out) != len(need):
            raise RuntimeError("frames missing: %s" % sorted(need - set(out))[:5])
        return out
