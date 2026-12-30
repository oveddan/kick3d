"""Step 2, before marking: the frames and the rules -> frames.json. Every second frame of each real-time shot, so nothing is chosen by looking at a picture or a result."""
import json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
assert (HERE / "frozen.json").exists() and not (HERE / "raw").exists() and not (HERE / "frames.json").exists()
B = json.loads((HERE / "bodies.json").read_text()); ix = {(e["shot"], e["frame"]): e for e in json.loads((ROOT / "pipeline/ronaldo/auto/index.json").read_text())["entries"]}
PICK = {"live": range(420, 439, 2), "high_wide": range(1165, 1184, 2), "behind": range(1449, 1468, 2)}
tune = json.loads((ROOT / "pipeline/ronaldo/feet/marks_side.json").read_text()); tt = {s: sorted(ix[s, int(f)]["t"] for f in tune[s]) for s in ("side_slow", "pitch_level")}
other = {"live": {414, 424, 427, 430, 446, 458, 474, 482}, "high_wide": {1150, 1172, 1176, 1180}}
out = []
for s, r in PICK.items():
    for f in r:
        e = ix[s, f]; k = f"{s}_{f}"; near = min(abs(e["t"] - x) for v in tt.values() for x in v)
        out.append(dict(id=k, shot=s, frame=f, t=round(B["t_of_frame"][k], 4), H_px=round(B["player_px"][k], 1), camera=B["camera_verdict"][k], centre=e["mask_centroid"],
            ms_to_nearest_tuning_mark_in_a_slow_shot=round(near * 1000), by_eye_marks_exist_in_dataset_ronaldo_test=f in other.get(s, ())))
(HERE / "frames.json").write_text(json.dumps(dict(
    written=time.strftime("%Y-%m-%d %H:%M:%S"), frames=out,
    choice="Real-time shots by RATE in pipeline/ronaldo/auto/tri_fit.py: live, high_wide, behind. Every second frame, ten per shot; the contact frames 431, 1176, 1458 (marked by eye for the camera check) are left out.",
    rules=dict(
        passes="each model marks each frame twice, in separate calls that see only one crop: a = square of 1.5 x his height centred on his outline (SAM 3), b = 1.7 x his height, shifted by 8 % of its side",
        threshold="5 % of his height in the picture (about 9 cm)",
        reference="largest set of 'visible' marks of one joint, all pairs within the threshold, holding at least 3 of the 4 marks and both models; the reference is their mean; otherwise the joint is dropped",
        primary="paired difference in error against the default over all reference joints (median), 90 % bootstrap over frames; a method beats the default only if the interval excludes 0",
        legs="primary: left/right as the reference names them. Secondary: per frame the legs are renamed if that lowers the error summed over ALL three methods, so no method is favoured",
        toe="mark = tip of the boot, body joint = big toe inside it. Primary: raw distance. Secondary: toe pushed out by 15 % of the foot, as in pipeline/ronaldo/feet")), indent=1))
for q in out: print(q)
