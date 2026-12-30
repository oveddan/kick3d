"""Run pipeline/workflow/kick3d.json locally through inference's ExecutionEngine. No account key, no network, nothing uploaded.

    pipeline/workflow/.venv/bin/python pipeline/workflow/run_local.py                       (defaults: the bicycle kick, four views)
    ... --joints PATH --cameras PATH --frames DIR --views live,side,goal,front --out DIR --workflow PATH

Views are a list: one image + one name per view go in as a batch, so any number of views works. A name with no
camera, no joints or no frame is fine (it is reported under skipped_views / left unannotated); a name with no
frame image is dropped from the batch because the engine needs an image per view, and is reported in `no_frame`.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]  # kick3d, and pitchcam (read-only)


def load_json(path):
    return json.loads(Path(path).read_text())


def run(workflow, joints, cameras, frames, views, flag_sigmas=3.0, draws=200, seed=0):
    """Run the Workflow definition on {view: image path}; returns the engine's single result dict (images as numpy)."""
    from roboflow_workflows.execution_engine.core import ExecutionEngine

    images, names, no_frame = [], [], []
    for v in views:
        p = Path(frames) / f"{v}.png"
        img = cv2.imread(str(p)) if p.exists() else None
        if img is None:
            no_frame.append(v)
            continue
        images.append(img)
        names.append(v)
    engine = ExecutionEngine.init(workflow_definition=workflow, init_parameters={}, max_concurrent_steps=1)
    result = engine.run(
        runtime_parameters={"image": images, "view_name": names, "joints": joints, "cameras": cameras,
                            "flag_sigmas": flag_sigmas, "draws": draws, "seed": seed},
        serialize_results=False)
    # One result row per view. Whole-pose outputs (3D joints, metrics) are the same in every row (the engine
    # repeats a scalar for each batch element); per-view outputs (overlay, reprojected pixels) differ.
    per_view = ("overlay", "reprojected_px")
    out = {k: v for k, v in result[0].items() if k not in per_view}
    out["overlays"] = [row["overlay"] for row in result]
    out["reprojected_px"] = {n: row["reprojected_px"] for n, row in zip(names, result)}
    return out, names, no_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workflow", default=HERE / "kick3d.json")
    ap.add_argument("--joints", default=ROOT.parent / "experiments/first_kick/marks/bicycle/joints.json")
    ap.add_argument("--cameras", default=ROOT.parent / "experiments/first_kick/results/bicycle/cameras_v2.json")
    ap.add_argument("--frames", default=ROOT.parent / "experiments/first_kick/frames/bicycle")
    ap.add_argument("--views", default=None, help="comma list; default: the views in the joints file")
    ap.add_argument("--out", default=HERE / "out")
    ap.add_argument("--flag-sigmas", type=float, default=3.0)
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()

    joints, cameras = load_json(a.joints), load_json(a.cameras)
    views = a.views.split(",") if a.views else list(joints)
    out, names, no_frame = run(load_json(a.workflow), joints, cameras, a.frames, views, a.flag_sigmas, a.draws)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    overlays = out.pop("overlays")
    for name, image in zip(names, overlays):
        cv2.imwrite(str(outdir / f"overlay_{name}.jpg"), image.numpy_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    out["no_frame"] = no_frame
    out["view_order"] = names
    (outdir / "result.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"views {names}; skipped {out['skipped_views']}; no frame {no_frame}")
    print(f"flags: {len(out['flags'])}; warnings: {len(out['warnings'])}; wrote {outdir}")


if __name__ == "__main__":
    main()
