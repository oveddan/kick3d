"""Step 1, run once BEFORE any mark exists: the three methods' 3D feet, refitted with their documented settings by their own unchanged code, compared with their stored results, and hashed -> bodies.json, frozen.json.

    uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python -B experiments/body/foottest/freeze.py"""
import hashlib, json, sys, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
if (HERE / "frozen.json").exists(): raise SystemExit("already frozen")
sys.path.insert(0, str(ROOT / "experiments/body/feetconf"))
import fits  # noqa: E402
from features import Q  # noqa: E402
import fit_feet  # noqa: E402  (feetlib put pipeline/ronaldo/feet on the path)
TF, I = Q.TF, Q.I
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()   # noqa: E731
Z = fits.saved()                      # stops if any input or code of the #33 results has changed since
P = Q.loaded(); sg = Z["S"]["c: jerk"]["ronaldo"]
OPT = {"default": None, "recipe32": fit_feet.options(), "conf33": dict(sigma=sg)}
SRC = {"default": "default", "recipe32": "recipe #32", "conf33": "c: jerk"}
RT = [p for p in P if p["e"]["shot"] in ("live", "high_wide", "behind")]
J = ("left_ankle", "right_ankle", "left_toe", "right_toe"); JJ = [I[n] for n in J]; grid = np.round(np.arange(-.46, .461, .02), 3)
out, chk = {}, {}
for m, o in OPT.items():
    F = fits.rfit(o); chk[m] = dict(max_cm_from_feetconf_fits_pkl=float(np.linalg.norm(F.at(fits.TG) - Z["R"]["ronaldo", SRC[m], "full", None]["X"], axis=-1).max() * 100))
    f = {"default": "pipeline/ronaldo/auto/fit/body.json", "recipe32": "pipeline/ronaldo/feet/fit/body.json"}.get(m)
    if f: b = json.loads((ROOT / f).read_text()); chk[m]["max_cm_from_stored_body_json"] = float(np.linalg.norm(F.at(np.array(b["t"])) - np.array(b["xyz"]), axis=-1).max() * 100)
    out[m] = dict(at_frames={p["e"]["shot"] + "_" + str(p["e"]["frame"]): F.at(p["t"]).reshape(16, 3)[JJ].round(5).tolist() for p in RT}, grid=F.at(grid)[:, JJ].round(5).tolist())
(HERE / "bodies.json").write_text(json.dumps(dict(units="metres", joints=J, t_of_frame={p["e"]["shot"] + "_" + str(p["e"]["frame"]): p["t"] for p in RT}, player_px={p["e"]["shot"] + "_" + str(p["e"]["frame"]): p["H"] for p in RT}, camera_verdict={p["e"]["shot"] + "_" + str(p["e"]["frame"]): p["verdict"] for p in RT}, grid_t=grid.tolist(), methods=out)))
files = ["experiments/body/foottest/bodies.json", "pipeline/ronaldo/cam2/cameras_v2.json", "pipeline/ronaldo/auto/index.json", "pipeline/ronaldo/auto/tri_fit.py", "pipeline/ronaldo/feet/feetlib.py", "pipeline/ronaldo/feet/fit_feet.py", "experiments/body/feetconf/fits.py", "experiments/body/feetconf/study.py", "experiments/body/feetconf/features.py"]
(HERE / "frozen.json").write_text(json.dumps(dict(
    frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), note="written before any mark of this test existed; nothing below may change afterwards",
    methods={
        "default": dict(what="pipeline/ronaldo/auto/tri_fit.py as is: five shots, v2 cameras", settings=dict(sig_frac=TF.SIG_FRAC, slow_shots_noise_factor="sqrt(3)", weak_camera_factor=2, knot_s=TF.KNOT, reject=Q.R0, readmit=Q.A0), stored={f: sha(f) for f in ("pipeline/ronaldo/auto/fit/body.json",)}),
        "recipe32": dict(what="pipeline/ronaldo/feet/fit_feet.py (issue #32): ankles and toes of side_slow and pitch_level get 2D noise 1 % of his height", settings=dict(slow=fit_feet.SLOW, feet_noise=fit_feet.FEET_NOISE), stored={f: sha(f) for f in ("pipeline/ronaldo/feet/fit/body.json",)}),
        "conf33": dict(what="experiments/body/feetconf/fits.py variant 'c: jerk' (issue #33, 'learned, jerk'): one noise per picture and foot joint from the 2D track's jerk, coefficients learned on the Pulisic clip", settings=dict(floor=fits.FLOOR, ceil=fits.CEIL, sigma_by_picture={k: np.round(v, 5).tolist() for k, v in sg.items()}, sigma_order="left ankle, left toe, right ankle, right toe; fraction of his height"), stored={f: sha(f) for f in ("experiments/body/feetconf/cache/fits.pkl", "experiments/body/feetconf/cache/study.json", "experiments/body/feetconf/results.json")})},
    refit_check=chk, inputs_and_code={f: sha(f) for f in files}), indent=1))
print(json.dumps(chk, indent=1))
