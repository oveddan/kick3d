"""Stand-in for pipeline/autocam/shots.py: only the paths and the Camera class (no fixed list of clips)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "ronaldo")); sys.path.insert(0, str(ROOT))
from pitchcam.camera import Camera  # noqa: E402,F401
