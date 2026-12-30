"""One request through the local engine with the hosted service's JPEG step imitated (pipeline/cuts_cloud/sandbox_like_hosted.py). Started by gaps.py streaks, in its own process,
because the engine's settings can only be chosen once a process.   jpeg.py REQUEST.json ANSWER.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "cuts_cloud"))
import run_cloud  # noqa: E402

q = json.loads(Path(sys.argv[1]).read_text())
rows = run_cloud.local(json.loads((ROOT / "workflows_hosted" / (q["workflow"] + ".json")).read_text()), sandbox=True)(q["inputs"])
Path(sys.argv[2]).write_text(json.dumps(rows, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
