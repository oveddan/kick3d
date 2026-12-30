"""Writes experiments/first_kick/sequence/kick_synthetic.json (a fit of the synthetic motion of test_fit.py, with kick.json's format) so check_on_frames.py can be tried before real data.
The synthetic skeleton sits at the real contact pelvis; away from contact it is NOT the real player's motion, so only the contact frame must line up with him."""
import json, sys
import numpy as np
import test_fit as T
from fit import *
ks = list(OFFSETS); raw = T.make_raw(np.random.default_rng(5), T.CAMS, ks)
res = T.run_fit(raw, ks, draws=0)
out = output(res, cameras_list(T.CAMS, res["P"][list(res["frames"]).index(0), JI["kick_hip"]]))
out["note"] = "approximate reconstruction: SYNTHETIC test motion, not the player"
(SEQ / "kick_synthetic.json").write_text(json.dumps(out)); print("wrote", SEQ / "kick_synthetic.json")
