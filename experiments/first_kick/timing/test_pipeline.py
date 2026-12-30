"""End-to-end check of the loading, crop-origin and stabilisation chain: synthetic marks are written in the exact file format of the real run
(per-model, per-frame crop grids, moving crop origins, per-frame cameras), then analyse.build_data + the fits must recover the known truth.
Run: uv run -q python experiments/first_kick/timing/test_pipeline.py        (offline, nothing is written outside work/)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse as an  # noqa: E402
import mark_neighbours as mn  # noqa: E402
from common import CONTACT, CROPS, SCRATCH, VIEWS  # noqa: E402

OUT = SCRATCH / "pipeline_test"


def write_marks(scen, rng, noise_grid=1.0):
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "raw").mkdir(parents=True)
    (OUT / "contact").mkdir()
    cams = an.load_cameras()
    run = mn.Run(out=OUT, fake=True)
    P0 = an.truth_points()
    vel = rng.normal(size=(an.J, 3)) * 0.05 + rng.normal(size=3) * 0.03
    tau, shift = np.array(scen["tau"], float), np.array(scen["shift"], float)
    for vi, v in enumerate(VIEWS):
        for k in an.KS:
            x0, y0, s = CROPS[v] if k == 0 else run.origin(v, k)
            px = cams[v][k].project(P0 + vel * (k + tau[vi])) + shift[vi]
            grid = (px - [x0, y0]) / s * 1000
            for m in an.MODELS:
                for rot in (0, 90):
                    g = grid + rng.normal(size=grid.shape) * noise_grid
                    pts = {j: {"status": "visible", "xy_grid": g[i].tolist()} for i, j in enumerate(an.JOINTS)}
                    if k == 0:
                        (OUT / "contact" / f"{m}__{v}__{rot}.json").write_text(json.dumps({"points": pts}))
                    else:
                        (OUT / "raw" / f"{m}__{v}__f{CONTACT[v] + k}__{rot}.json").write_text(json.dumps({"points": pts, "origin": [x0, y0, s]}))
    return cams


def check(name, scen):
    rng = np.random.default_rng(3)
    cams = write_marks(scen, rng)
    D, _ = an.build_data(OUT / "raw", cams, OUT / "contact")
    allj = np.ones(an.J, bool)
    t = an.fit(D, an.MODELS_ALL["time"], allj)
    s = an.fit(D, an.MODELS_ALL["shift"], allj)
    print(f"{name}: marks {int(D.M.sum())}/{D.M.size}")
    print(f"  time fit  tau {dict(zip(VIEWS, t['tau'].round(2)))} (truth {scen['tau']})  rms {t['rms_sigma']:.2f} sigma")
    print(f"  shift fit {dict(zip(VIEWS, [x.round(1).tolist() for x in s['shift']]))} (truth {scen['shift']})  rms {s['rms_sigma']:.2f} sigma")
    return t, s


t, s = check("time scenario", an.SCENARIOS["time"])
assert np.allclose(t["tau"], an.SCENARIOS["time"]["tau"], atol=0.15), "time offsets not recovered through the real-format chain"
assert t["rms_sigma"] < 0.5
t, s = check("shift scenario", an.SCENARIOS["shift"])
assert np.allclose(s["shift"], an.SCENARIOS["shift"]["shift"], atol=2.5), "shifts not recovered through the real-format chain"
assert s["rms_sigma"] < 0.5
print("PIPELINE TEST PASSED")
