"""The feet recipe: pipeline/ronaldo/auto/tri_fit.py's default fit (five shots, v2 cameras) with ONE change: the 2D noise assumed for ankles and toes in the two slow replays (side_slow, pitch_level)
is 1 % of his height instead of 3 % x sqrt(3). Everything else, the other three shots included, is as in tri_fit.py, which is not changed.

    uv run -q --with numpy --with scipy --with matplotlib --with opencv-python-headless python pipeline/ronaldo/feet/fit_feet.py      # about 10 s; writes fit/body.json, same format as ../auto/fit/body.json"""
import json
import numpy as np
import feetlib as Q

SLOW, FEET_NOISE = ("side_slow", "pitch_level"), .01


def options():
    m = np.ones(16); m[Q.FOOT] = FEET_NOISE / (Q.TF.SIG_FRAC * 3 ** .5); return dict(mult={s: m for s in SLOW})


def main():
    F = Q.fit(options(), name="feet recipe"); d = Q.HERE / "fit"; d.mkdir(exist_ok=True); Q.TF.DEST = d; Q.TF.body_json(Q.loaded(), F, dict(answered=len(Q.loaded()), used=len(F.P)))
    b = json.loads((d / "body.json").read_text()); b["recipe"] = "ankles and toes in side_slow and pitch_level: 2D noise 1 % of his height (default 3 % x sqrt 3); sd_m of the feet is smaller partly because of that assumption"; (d / "body.json").write_text(json.dumps(b)); print("wrote", d / "body.json"); return F


if __name__ == "__main__": main()
