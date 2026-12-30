"""Does the camera head really stay put? Two checks per frame pair, on tracked points only:
  parallax   turn + zoom fitted to the far background (stands), then the leftover motion of the grass. Zero if the head is fixed.
  move       camera b fitted to the grass (as ground points seen by camera a) and the stands (at infinity) with its position free.
    uv run -q --with matplotlib python experiments/camera/flow/test_translation.py    -> translation.json
"""
from test_pitch_level import *  # noqa: F401,F403
from scipy.optimize import least_squares


def pair(LG, LA, cam, a, b, kd):
    pg, qg = LG.get(a, b); p, q = LA.get(a, b); m = grass_mask(LA.v.get(a)); y = np.arange(1080)[:, None] * (m > 0)
    # background = above the highest grass, by a margin
    top = np.percentile(np.nonzero(m)[0], 0.5) - 15; far = p[:, 1] < top; pf, qf = p[far], q[far]
    if len(pf) < 30 or len(pg) < 40: return None
    if len(pf) >= 30:
        x, _, rms, n = relative(pf, qf, cam.focal, kd)
    c = make(cam, rodrigues(x[:3]) @ cam.rotation, cam.focal * np.exp(x[3]))
    X = cam.on_ground(pg); ok = (np.linalg.norm(X - cam.position, axis=1) < 90) & ((X - cam.position) @ cam.rotation[2] > 0); X, qq = X[ok], qg[ok]
    r = qq - c.project(X); near = pg[ok][:, 1] > 800
    d = cam.rays(pf); wf, wg = 1 / np.sqrt(len(pf)), 1 / np.sqrt(len(X))

    def res(z, free=True):
        k = add(c, z[:4], cam.position + (z[4:7] if free else 0))
        return np.concatenate([((k.project(k.position + d) - qf) * wf).ravel(), ((k.project(X) - qq) * wg).ravel()]) * 10
    zf = least_squares(lambda z: res(z), np.zeros(7), x_scale=[1e-3] * 4 + [.1] * 3, loss="soft_l1", f_scale=.5)
    z0 = least_squares(lambda z: res(np.r_[z, 0, 0, 0]), np.zeros(4), x_scale=[1e-3] * 4, loss="soft_l1", f_scale=.5)
    rm = lambda v: round(float(np.sqrt(np.mean((v / 10) ** 2) * len(v) / 2)), 2)
    P = points((11.27, -2.17)) if cam.position[1] > -70 else None
    return dict(a=a, b=b, far_points=int(len(pf)), grass_points=int(len(X)), far_fit_rms=round(rms, 2), grass_leftover_px=np.median(r, 0).round(2).tolist(),
                grass_near_leftover_px=np.median(r[near], 0).round(2).tolist() if near.sum() > 5 else None, move_m=zf.x[4:7].round(3).tolist(),
                rms_fixed=rm(res(np.r_[z0.x, 0, 0, 0])), rms_free=rm(res(zf.x)))


if __name__ == "__main__":
    out = {}
    for shot, pairs in (("ronaldo_pitch_level", [(3131, k) for k in (3132, 3136, 3141, 3146, 3151, 3156)] + [(3164, k) for k in (3169, 3174, 3184, 3189)] + [(k, 3164) for k in (3139, 3144, 3149, 3154, 3159)]),
                        ("ronaldo_high_wide", [(1120, 1130), (1120, 1145), (1150, 1175), (1180, 1205)]), ("ronaldo_live", [(380, 390), (380, 405), (410, 435), (440, 465)]),
                        ("pulisic_live", [(148, 173), (248, 273), (290, 315)])):
        s = SHOTS[shot]; cams, _ = solved(shot); kd = float(np.median([kd_of(c) for c in cams.values()]))
        LG, LA = (Links(shot, s["video"], m, kd, s["graphics"]) for m in ("grass", "all")); out[shot] = []
        print("##", shot)
        for a, b in pairs:
            r = pair(LG, LA, cams[a], a, b, kd)
            if r: out[shot].append(r); print(r)
            else: print(a, b, "too few points", len(LG.get(a, b)[0]), len(LA.get(a, b)[0]))
        LG.save(); LA.save()
    (CACHE / "translation.json").write_text(json.dumps(out, indent=1))
