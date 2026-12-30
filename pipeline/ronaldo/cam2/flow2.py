"""The tracker of experiments/camera/flow, reading my PNG frames and keeping its cache in work/ (experiments/camera/flow is not touched)."""
import sys
from pathlib import Path
import cv2
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT.parent / "experiments/camera/flow")); sys.path.insert(0, str(HERE))
import flow_camera as fc  # noqa: E402
from extract import FRAMES  # noqa: E402
fc.CACHE = HERE / "work"


class Pngs(fc.Video):
    def __init__(self): self.cache = {}

    def get(self, n):
        if n not in self.cache:
            im = cv2.imread(str(FRAMES / f"{n}.png"))
            if im is None: raise IOError(f"no frame {n}")
            if len(self.cache) > 80: self.cache.pop(next(iter(self.cache)))
            self.cache[n] = im
        return self.cache[n]


LOGO = [(1640, 0, 1900, 140)]


def links(shot, mode, kd=0.0): return fc.Links(f"ronaldo_{shot}", Pngs(), mode, kd, LOGO)
