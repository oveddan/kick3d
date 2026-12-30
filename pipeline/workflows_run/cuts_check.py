"""Step (a) both ways on the seven clips: the file read here, and the file sent to Roboflow in pieces. Writes cuts.json.
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/cuts_check.py"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "workflows_local"), str(ROOT / "workflows_hosted")]
import engine  # noqa: E402
import hosted  # noqa: E402
import kit  # noqa: E402
import run  # noqa: E402
from score import FILM  # noqa: E402

if __name__ == "__main__":
    kit.paths()
    rows = []
    for clip, film in FILM.items():
        path = ROOT.parent / "video" / film
        local = lambda name, **x: engine.plain(engine.run(json.loads((ROOT / run.STEPS[name][1]).read_text()), dict(x, path=str(path)))[0])[0]      # noqa: E731
        there = lambda name, **x: hosted.run("../" + run.STEPS[name][1][:-5], x)[0][0]      # noqa: E731
        t = time.time()
        here = local("video-to-shots")
        row = dict(clip=clip, file_mb=round(path.stat().st_size / 1e6, 1), local_seconds=round(time.time() - t, 1), shots=len(here["shots"]), whole_file_fits_one_request=path.stat().st_size <= run.PIECE)
        t = time.time()
        try:
            p = local("video-to-pieces", most=run.PIECE)
            row.update(pieces=len(p["pieces"]), pieces_mb=[round(q["bytes"] / 1e6, 1) for q in p["pieces"]], cut_seconds=round(time.time() - t, 1), frames_same=p["frames"] == here["frames"])
            with ThreadPoolExecutor(8) as pool:
                found = list(pool.map(lambda q: there("kick3d-piece-cuts", piece=q), p["pieces"]))
            row.update(frames_sent=[q["frames"] for q in p["pieces"]], frames_decoded=[f["decoded"] for f in found], block_seconds=[f["seconds"] for f in found])
            shots = there("kick3d-join-cuts", candidates=[c for f in found for c in f["candidates"]], fps=p["fps"], frames=p["frames"])["shots"]
            a, b = [s[0] for s in here["shots"]], [s[0] for s in shots]
            row.update(hosted_shots=len(shots), same=a == b, only_local=sorted(set(a) - set(b)), only_hosted=sorted(set(b) - set(a)))
        except Exception as error:  # noqa: BLE001
            row["error"] = str(error)[:500]
        rows.append(dict(row, hosted_seconds=round(time.time() - t, 1)))
        print(json.dumps(rows[-1]), flush=True)
    (HERE / "cuts.json").write_text(json.dumps(rows, indent=1) + "\n")
