"""Write pipeline/ronaldo/cameras.json (same layout as experiments/ball/ball_track/cameras.json: views -> offset from contact -> frame entry) and the
angles between the shots' lines of sight to him at contact.
    uv run python pipeline/ronaldo/finalize.py
"""
import itertools
import json

import numpy as np

from common import HERE, SHOTS, cam_of

HIP = np.array(json.load(open(HERE / "work" / "playercheck_live_high_wide_behind_side_slow_pitch_level.json"))["joints"]["hip"]["xyz"])
USABLE = {"live": "usable", "high_wide": "usable", "behind": "usable, weakest of the kept", "side_slow": "usable",
          "pitch_level": "usable", "low_goal": "dropped: long-lens depth ambiguity, misses the other views' 3D points by 120+ px",
          "tight": "dropped: unsolvable (one or two nearly parallel lines, he is out of the picture at contact)"}
views, angles, dirs = {}, {}, {}
for shot, cfg in SHOTS.items():
    c0 = cfg["contact"]
    entry = {}
    if shot == "tight":
        for f in range(cfg["stretch"][0], cfg["stretch"][1] + 1):
            entry[str(f - c0)] = dict(offset=f - c0, frame=f, camera=None, verdict="unsolvable", paint_rms_px=None, n_features=0,
                                      source="not solved: whip-pan tight shot, at most two nearly parallel lines in view; contact (about 1732, +-2) happens above the top edge of the picture")
        views[shot] = dict(status=USABLE[shot], contact_frame=c0, contact_note="estimated from his pose, ball and foot not in picture", frames=entry)
        continue
    S = json.load(open(HERE / "work" / f"{shot}_solved.json"))
    for f, o in sorted(S["frames"].items(), key=lambda kv: int(kv[0])):
        f = int(f)
        e = dict(offset=f - c0, frame=f, camera=o["camera"], verdict=o["verdict"], paint_rms_px=o["paint_rms_px"],
                 heldout_rms_px=o.get("heldout_rms_px"), n_features=o["n_features"], n_heldout=o.get("n_heldout"),
                 spread=o.get("spread"), per_feature=o.get("per_feature"), source=o.get("source"))
        if shot == "low_goal":
            e["verdict_paint"] = e["verdict"]
            e["verdict"] = "fail"
            e["note"] = "shot dropped: paint fits but the camera's distance is not pinned (see README)"
        entry[str(f - c0)] = e
    views[shot] = dict(status=USABLE[shot], contact_frame=c0, model=S["summary"], frames=entry)
    c = cam_of(S["frames"][str(c0)]["camera"])
    d = HIP - c.position
    dirs[shot] = d / np.linalg.norm(d)
for a, b in itertools.combinations(dirs, 2):
    angles[f"{a}-{b}"] = round(float(np.degrees(np.arccos(np.clip(dirs[a] @ dirs[b], -1, 1)))), 1)
note = ("Cameras for the Ronaldo overhead kick (video/Nt8198a0acA, 25 fps). Axes: origin mid goal line of the goal he scores in, "
        "x into the pitch, y along the goal line (+y = far side from the main camera), z up, metres. camera: position, rotation "
        "(world to camera, x right y down z forward), focal px, k1 (normalised radial term; principal point = image centre). "
        "Offsets count video frames from each shot's own contact frame; replays are not time-mapped (side_slow and low_goal are slow motion).")
json.dump(dict(note=note, note_verdict="good = used paint rms <= 2 px over >= 3 features, held-out <= 3 px where seen, spread >= 0.04; "
               "weak = in between or carried by background matches; fail = used > 3.5 px or held-out > 5 px; unsolvable = no camera.",
               pitch=json.load(open(HERE / "pitch.json")), hip_at_contact=HIP.round(3).tolist(), angles_deg_at_contact=angles, views=views),
          open(HERE / "cameras.json", "w"))
print(json.dumps(angles, indent=0))
for s, v in views.items():
    vs = [e["verdict"] for e in v["frames"].values()]
    print(s, len(vs), {k: vs.count(k) for k in ("good", "weak", "fail", "unsolvable")})
