"""Leave one view out: refit without each view in turn; spread of strike speed, bounce, post hit and line crossing.
Gives a more honest +- than the fit's own sd (which ignores camera error). Writes experiments/ball/ball_track/leave_one_out.json."""
import json
from track import *

def main():
    cams = load_cams(); tm = time_maps(); R0 = json.load(open(BALL / "fit_report.json"))
    D = json.load(open(BALL / "detections.json")); det = {v: {int(k): np.array(p) for k, p in d.items()} for v, d in D["det"].items()}
    events = [(t, float(x)) for t, x in zip(R0["event_types"], [0] * 9)]
    p0 = np.array(R0["params"]); t_net = R0["t_net"]
    path = smooth({t: x for t, x in triangulated(det, cams, tm).items() if t <= 66})
    sizes = sizes_for(det, cams, tm, path); out = {}
    for drop in ("none", "live", "side", "front", "low", "goal"):
        obs = [o for o in make_obs(det, cams, tm, sizes) if o["t"] <= t_net and o["view"] != drop]
        m, fit, _ = run_fit(obs, cams, [(t, 0.0) for t in R0["event_types"]], path, t_net + 1, x0=p0.copy())
        d = m.unpack(fit.x); f = m.flight(d)
        tt = np.arange(40, t_net, 0.01); X = f.pos(tt); i = int(np.argmax(X[:, 0] <= 0))
        ev = sorted(d["events"], key=lambda e: e[0])
        out[drop] = dict(v_out=float(np.linalg.norm(d["vpost"])), v_in=float(np.linalg.norm(d["vpre"])), strike=d["x"].tolist(),
                         bounce_t=float(ev[0][0]), bounce_xy=f.pos(ev[0][0])[0][:2].tolist(), post_t=float(ev[1][0]),
                         line_t=float(tt[i]), line_y=float(X[i, 1]), line_z=float(X[i, 2]))
        print(drop, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in out[drop].items()}, flush=True)
    (BALL / "leave_one_out.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
