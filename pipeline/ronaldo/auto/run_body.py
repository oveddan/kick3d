"""Send Ronaldo's crops and masks to SAM 3D Body on fal.ai. The calling code is experiments/body/baseline/sam3d/run_sam3d.py's own; only the list of pictures is ours.

    uv run -q python pipeline/ronaldo/auto/run_body.py --dry-run     # count and cost; no key, no network
    uv run -q python pipeline/ronaldo/auto/run_body.py               # one 1Password prompt, one call per picture, cap $5.00

Reads index.json and crops/ (made by track.py); every picture must have its mask. Raw answers go to raw/<id>.json, one line per accepted call to cost.log.
Resumable, and the cap counts all earlier runs. Meshes are not downloaded unless --mesh is given (about 0.75 MB each; the 2D joints do not need them).
"""
import argparse
import json
import sys
import urllib.parse

import lib as L

sys.path.insert(1, str(L.ROOT.parent / "experiments/body/baseline/sam3d"))
import run_sam3d as R  # noqa: E402


def main(argv=None):
    R.install_scrubbing()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cap", type=float, default=5.00, help="hard cost cap in dollars, over all runs"); p.add_argument("--est", type=float, default=R.EST_PER_CALL)
    p.add_argument("--shot", default=",".join(L.SHOTS)); p.add_argument("--limit", type=int, help="only the first N unanswered pictures")
    p.add_argument("--skip-uncertain", action="store_true", help="leave out frames track.py marked as uncertain")
    p.add_argument("--mesh", action="store_true"); p.add_argument("--send", choices=["data-uri", "storage"], default="data-uri")
    p.add_argument("--root", default=str(L.HERE), help=argparse.SUPPRESS); p.add_argument("--base-url", default=R.BASE, help=argparse.SUPPRESS)
    p.add_argument("--poll", type=float, default=1.0, help=argparse.SUPPRESS); p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    root = L.Path(a.root)
    if not (root / "index.json").exists():
        raise SystemExit("no index.json: run seg_all.py and then track.py first")
    entries = [e for e in L.load(root / "index.json")["entries"] if e["shot"] in a.shot.split(",") and not (a.skip_uncertain and e["uncertain"])]
    bad = [e["id"] for e in entries if not all((root / "crops" / f"{e['id']}{x}").exists() for x in (".jpg", "_mask.png"))]
    if bad:
        raise SystemExit(f"{len(bad)} pictures have no crop or no mask ({', '.join(bad[:5])}): run track.py again")
    if a.limit:
        entries = [e for e in entries if not R.done(root, e["id"])][:a.limit]
    R.say(f"will contact: {urllib.parse.urlparse(a.base_url).netloc} (and the status and result addresses it returns)"
          f"{', rest.alpha.fal.ai for uploads' if a.send == 'storage' else ''}{', and its file host for meshes' if a.mesh else ''}; 1Password through local `op` once ({R.OP_ACCOUNT})")
    args = argparse.Namespace(out=str(root), est=a.est, cap=a.cap, dry_run=a.dry_run, base_url=a.base_url, send=a.send, poll=a.poll, mhr=False, glb=False)
    R.plan = lambda *_: entries                      # our pictures instead of Pulisic's; run_sam3d.run does the rest
    if not a.mesh:
        R.save_meshes = lambda *_: None
    return R.run(args)


if __name__ == "__main__":
    sys.exit(main())
