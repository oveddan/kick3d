"""Fit the piecewise flight to the 2D detections of all views (see README)."""
import numpy as np
from scipy.optimize import least_squares
from flight import Flight, FPS, R
from common import *

KD0, KD_SD = 0.013, 0.006          # 1/m: rho Cd A / (2 m) for a size-5 ball, Cd ~0.25 (light drag)
BASE_SIGMA = {"live": 1.0, "side": 1.0, "front": 1.5, "low": 1.5, "goal": 5.0}
GOAL_LINE_WINDOW = (48, 64)        # real frames where the in-goal view gets full weight
GOAL_SIGMA_LINE = 1.5

def sigma(v, t, size):
    s = BASE_SIGMA[v] + 0.12 * size
    if v == "goal" and GOAL_LINE_WINDOW[0] <= t <= GOAL_LINE_WINDOW[1]: s = GOAL_SIGMA_LINE + 0.12 * size
    return s

class Model:
    """params: x_strike(3) v_pre(3) v_post(3) kd, time offsets for side/front/low/goal (frames, live = reference),
    in-goal clock scale after and before the strike, then per event: t, v_after(3); then Magnus vectors (pre, post, per event).
    In-goal view: its new pictures are counted (time_maps) and scaled, t = s * u + o, s free, since its slow-motion
    pictures need not be exactly 1/60 s apart."""
    OFFV = ("side", "front", "low", "goal")
    W_SD = 0.3       # Magnus coefficient vector (1/s): a = w x v; |w| = 0.15 gives ~3 m/s^2 at 20 m/s
    def __init__(self, obs, cams, events, t_end=100.0, spin=True, t_start=-50.0):
        self.obs = obs; self.cams = cams; self.ev_types = [e[0] for e in events]; self.t_end = t_end; self.spin = spin; self.t_start = t_start
        self.n_ev = len(events)
    def unpack(self, p):
        d = dict(x=p[0:3], vpre=p[3:6], vpost=p[6:9], kd=p[9], off=dict(zip(self.OFFV, p[10:14])), gscale=p[14], gscale_pre=p[15])
        evs = []; i = 16
        for _ in range(self.n_ev):
            evs.append((p[i], p[i + 1:i + 4], None)); i += 4
        if self.spin:
            d["wpre"], d["wpost"] = p[i:i + 3], p[i + 3:i + 6]; i += 6
            evs = [(t, va, p[i + 3 * j:i + 3 * j + 3]) for j, (t, va, _) in enumerate(evs)]
        else:
            d["wpre"] = d["wpost"] = None
        d["events"] = evs
        return d
    def n_params(self): return 16 + 4 * self.n_ev + (6 + 3 * self.n_ev if self.spin else 0)
    def flight(self, d):
        return Flight(d["x"], d["vpre"], d["vpost"], sorted(d["events"], key=lambda e: e[0]), d["kd"], w_pre=d["wpre"], w_post=d["wpost"], t_start=self.t_start, t_end=self.t_end)
    def obs_time(self, d, o):
        v, k, t = o["view"], o["k"], o["t"]
        if v == "live": return float(t)
        if v == "goal": return (d["gscale"] if t >= 0 else d["gscale_pre"]) * t + d["off"]["goal"]
        return t + d["off"][v]
    def residuals(self, p, with_priors=True):
        d = self.unpack(p); f = self.flight(d); r = []
        for o in self.obs:
            ts = self.obs_time(d, o)
            X = f.pos(ts)[0]; q = self.cams[o["view"]][o["k"]].project(X)[0]
            e = (q - o["px"]) / o["sigma"]
            r.append(np.nan_to_num(e, nan=50.0))
        r = np.concatenate(r)
        if with_priors:
            pr = [(d["kd"] - KD0) / KD_SD, (d["gscale"] - 1.0) / 0.3, (d["gscale_pre"] - 1.0) / 0.3]
            for v in ("side", "front", "low"): pr.append(d["off"][v] / 1.0)
            for (t, va, _), typ in zip(d["events"], self.ev_types):
                if typ == "bounce": pr.append((f.pos(t)[0][2] - R - 0.002) / 0.001)   # centre at 0.11 m (+2 mm), never below
            if self.spin:
                pr += list(d["wpre"] / self.W_SD) + list(d["wpost"] / self.W_SD)
                for t, va, w in d["events"]: pr += list(w / self.W_SD)
            r = np.concatenate([r, pr])
        return r

def make_obs(det, cams, tm, sizes):
    obs = []
    for v, dd in det.items():
        for k, px in dd.items():
            if k not in tm[v] or k not in cams[v]: continue
            t = tm[v][k]; sz = sizes.get((v, k), 10.0)
            obs.append(dict(view=v, k=k, t=t, px=np.asarray(px, float), sigma=sigma(v, t, sz), size=sz))
    return obs
