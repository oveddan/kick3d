"""Write scene/sample.json: the contact pose with obviously synthetic motion.

The pose at offset 0 is skeleton_v3.json result2 (consensus marks gave shorter,
less realistic bones). Every other frame is made up: he stands, pushes off, rises on a
ballistic arc and turns into the pose, the legs scissor, and the ball follows a straight-ish path.
It is only for building the scene, and is marked "sample": true.

Run: python3 scene/make_sample.py
"""
import json
import math
from pathlib import Path

BALL_R = 0.11
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "sample.json"

BONES = [
    ["head", "neck"],
    ["neck", "reach_sho"], ["neck", "other_sho"],
    ["reach_sho", "reach_elb"], ["reach_elb", "reach_wri"],
    ["other_sho", "other_elb"], ["other_elb", "other_wri"],
    ["kick_hip", "trail_hip"],
    ["kick_hip", "kick_knee"], ["kick_knee", "kick_ank"], ["kick_ank", "kick_toe"],
    ["trail_hip", "trail_knee"], ["trail_knee", "trail_ank"], ["trail_ank", "trail_toe"],
]


def add(a, b): return [a[i] + b[i] for i in range(3)]
def sub(a, b): return [a[i] - b[i] for i in range(3)]
def mul(a, s): return [x * s for x in a]
def norm(a):
    n = math.sqrt(sum(x * x for x in a))
    return [x / n for x in a]


def rot_y(p, pivot, ang):
    """Rotate p about a y-parallel axis through pivot (x, z plane)."""
    d = sub(p, pivot)
    c, s = math.cos(ang), math.sin(ang)
    return add(pivot, [d[0] * c + d[2] * s, d[1], -d[0] * s + d[2] * c])


def main():
    v3 = json.loads((ROOT / "results/bicycle/skeleton_v3.json").read_text())
    pose = {k: list(v) for k, v in v3["result2"].items()}
    ball0 = pose.pop("ball")

    hip_c = mul(add(pose["kick_hip"], pose["trail_hip"]), 0.5)
    axis = norm(sub(hip_c, pose["head"]))
    pose["neck"] = add(pose["head"], mul(axis, 0.2))
    sho_c = add(pose["head"], mul(axis, 0.27))
    pose["other_sho"] = sub(mul(sho_c, 2), pose["reach_sho"])
    estimated = {"neck", "other_sho"}

    leg_kick = ["kick_knee", "kick_ank", "kick_toe"]
    leg_trail = ["trail_knee", "trail_ank", "trail_toe"]
    arm = ["reach_elb", "reach_wri"]

    # ball: comes in from the wing, leaves towards the goal
    v_in = [0.6, -14.0, -2.5]          # m/s, made up
    v_out = [-22.0, 14.0, -1.0]         # m/s, made up

    # Launch (all made up): stand upright, push off at TAKEOFF, rise on a ballistic arc
    # and turn into the contact pose, which is the only real part.
    FIRST, LAST, TAKEOFF = -36, 12, -18
    d = sub(pose["head"], hip_c)
    A = math.atan2(-d[0], d[2])                    # turns the contact pose upright (x-z plane)
    up = {k: rot_y(p, hip_c, A) for k, p in pose.items()}
    foot_low = min(up[k][2] for k in ("kick_ank", "kick_toe", "trail_ank", "trail_toe"))
    hip_stand = hip_c[2] - foot_low + 0.02          # hip height with the lowest foot on the grass
    tt = -TAKEOFF / 60.0
    v_up = (hip_c[2] - hip_stand + 4.9 * tt * tt) / tt   # so the hips reach the contact height at contact
    v_h = (1.1, -1.4)                               # sideways drift while airborne, m/s

    def smooth(x):
        x = max(0.0, min(1.0, x))
        return x * x * (3 - 2 * x)

    def hip_z(off):
        if off <= TAKEOFF:
            return hip_stand
        t = (off - TAKEOFF) / 60.0
        return hip_stand + v_up * t - 4.9 * t * t

    def hip_xy(off):
        tcl = max(off, TAKEOFF) / 60.0
        return [hip_c[0] + v_h[0] * tcl, hip_c[1] + v_h[1] * tcl]

    frames, hips = [], {}
    for off in range(FIRST, LAST + 1):
        t = off / 60.0
        ang = A * (1 - smooth((off - TAKEOFF) / (0 - TAKEOFF))) if off < 0 else 0.0
        if off > 0:
            ang = -0.035 * off
        j = {}
        for name, p in pose.items():
            q = list(p)
            if off > 0:
                if name in leg_kick:
                    q = rot_y(q, pose["kick_hip"], -0.06 * off)
                if name in leg_trail:
                    q = rot_y(q, pose["trail_hip"], 0.035 * off)
                if name in arm:
                    q = rot_y(q, pose["reach_sho"], 0.02 * off)
            q = rot_y(q, hip_c, ang)
            j[name] = q
        hc = mul(add(j["kick_hip"], j["trail_hip"]), 0.5)
        hz, hxy = hip_z(off), hip_xy(off)
        sh = [hxy[0] - hc[0], hxy[1] - hc[1], hz - hc[2]]
        for name in j:
            j[name] = add(j[name], sh)
        hips[off] = add(hc, sh)
        joints = {}
        for name, q in j.items():
            if name == "reach_wri" and off > 8:
                joints[name] = None          # test: joint lost in late frames
                continue
            status = "estimated" if name in estimated or off < -30 or off > 9 else "seen"
            joints[name] = {"xyz": [round(x, 4) for x in q], "status": status}
        joints["other_elb"] = None           # test: never marked
        joints["other_wri"] = None
        base, vel = (ball0, v_in) if off <= 0 else (ball0, v_out)
        ball = add(base, mul(vel, t))
        ball[2] = max(BALL_R, ball[2] - 4.9 * t * t) if off > -30 else BALL_R
        frames.append({
            "offset": off, "t": round(t, 4), "key": off in (-36, -24, -18, -12, 0, 12),
            "joints": joints, "ball": [round(x, 4) for x in ball],
        })

    # body point (hip midpoint): speed and upward speed from the synthetic hips, made-up sds
    for fr in frames:
        o = fr["offset"]
        lo, hi = hips.get(o - 1, hips[o]), hips.get(o + 1, hips[o])
        n = (1 if o - 1 in hips else 0) + (1 if o + 1 in hips else 0)
        v = [(hi[i] - lo[i]) * 60.0 / max(n, 1) for i in range(3)]
        sp = math.sqrt(sum(x * x for x in v))
        fr["body"] = {"xyz": [round(x, 4) for x in hips[o]], "speed": round(sp, 3), "speed_sd": 0.5 + 0.02 * abs(o),
                      "up_speed": round(v[2], 3), "up_speed_sd": 0.45 + 0.02 * abs(o),
                      "height": round(hips[o][2], 4), "height_sd": 0.05 + 0.002 * abs(o)}
    takeoff = {"offset": TAKEOFF, "offset_sd": 2.0, "speed": round(math.hypot(v_up, *v_h), 3), "speed_sd": 0.6,
               "up_speed": round(v_up, 3), "up_speed_sd": 0.5}

    cams_src = json.loads((ROOT / "results/bicycle/cameras_v3.json").read_text())
    cameras = []
    for name in ("live", "side", "front", "low"):
        c = cams_src[name]
        fwd = c["rotation"][2]
        pos = c["position"]
        dist = math.dist(pos, hip_c)
        look = add(pos, mul(fwd, dist))
        fov = math.degrees(2 * math.atan(c["size"][1] / 2 / c["focal"]))
        cameras.append({"name": name, "position": [round(x, 3) for x in pos],
                        "look": [round(x, 3) for x in look], "fov": round(fov, 3)})

    out = {
        "fps": 60, "units": "m", "note": "approximate reconstruction",
        "sample": True,
        "sample_note": "Contact pose from skeleton_v3 result2; all motion is synthetic placeholder.",
        "bones": BONES, "frames": frames, "takeoff": takeoff, "cameras": cameras,
    }
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
