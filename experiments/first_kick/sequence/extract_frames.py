"""Decode the video once and save the 7 marked offsets for the four views to experiments/first_kick/sequence/frames/<view>_<offset>.png,
plus all 25 steps -12..+12 at reduced size are NOT saved (only the 7 are needed). Also writes experiments/first_kick/sequence/sheet.jpg (player strip)."""
import cv2
import numpy as np
from seqcommon import *

want = {}
for v in VIEWS:
    for k in OFFSETS:
        want[frame_of(v, k)] = (v, k)
cap = cv2.VideoCapture(str(VIDEO))
(SEQ / "frames").mkdir(exist_ok=True)
for n in range(max(want) + 1):
    ok, f = cap.read()
    assert ok
    if n in want:
        v, k = want[n]
        cv2.imwrite(str(frame_png(v, k)), f)
# the contact frame must be identical to the project's reference frame
for v in VIEWS:
    a, b = cv2.imread(str(frame_png(v, 0))), cv2.imread(str(ROOT / f"experiments/first_kick/frames/bicycle/{v}.png"))
    assert np.array_equal(a, b), v
print("frames saved; contact frames identical to experiments/first_kick/frames/bicycle")
