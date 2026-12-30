"""Save kick3d-who-goalkeeper in the private 3d-sports workspace so that it opens in the app. Creates only.
    KICK3D_KEYHELPER=http://127.0.0.1:8797 python3 -B pipeline/workflows_hosted/who_goalkeeper/save.py"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hosted  # noqa: E402

hosted.HERE = HERE                     # the definition is read from this folder
sys.argv = ["save.py", "kick3d-who-goalkeeper"]
runpy.run_path(str(HERE.parent / "save.py"))
