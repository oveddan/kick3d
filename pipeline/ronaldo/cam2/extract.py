"""Read the video from the start, frame by frame (no seeking), and keep the frames needed as PNG in FRAMES."""
import os, sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[2]
FRAMES = Path(os.environ.get("CAM2_FRAMES", Path(__file__).resolve().parent / "work/frames"))
WANT = set(range(1570, 1770)) | set(range(3099, 3215)) | set(range(3220, 3354, 6))
if __name__ == "__main__":
    FRAMES.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT.parent / "video/Nt8198a0acA/source.f616.mp4"))
    for n in range(max(WANT) + 1):
        if not cap.grab(): sys.exit(f"stopped at {n}")
        if n in WANT:
            cv2.imwrite(str(FRAMES / f"{n}.png"), cap.retrieve()[1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
