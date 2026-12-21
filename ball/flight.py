"""Piecewise ball flight: gravity + quadratic drag (+ optional Magnus) between events; position continuous at events,
velocity free to jump (strike, bounce, deflection). Times in real frames (60 fps), live view's clock, strike at t = 0."""
import numpy as np
G = np.array([0, 0, -9.81]); FPS = 60.0; R = 0.11

def rk4(x, v, dt, kd, w, n):
    """n steps from (x, v); returns arrays of positions, velocities (n+1)."""
    X = [x]; V = [v]
    def acc(v):
        s = np.linalg.norm(v)
        return G - kd * s * v + np.cross(w, v)
    for _ in range(n):
        a1 = acc(v); k1x, k1v = v, a1
        a2 = acc(v + 0.5 * dt * k1v); k2x, k2v = v + 0.5 * dt * k1v, a2
        a3 = acc(v + 0.5 * dt * k2v); k3x, k3v = v + 0.5 * dt * k2v, a3
        a4 = acc(v + dt * k3v); k4x, k4v = v + dt * k3v, a4
        x = x + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x); v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        X.append(x); V.append(v)
    return np.array(X), np.array(V)

class Flight:
    """segments: list of dicts {t0, t1, x0, v0, w}. Evaluate position/velocity at any real time (frames)."""
    STEP = 0.1   # frames
    def __init__(self, x_strike, v_pre, v_post, events, kd, w_pre=None, w_post=None, t_start=-50.0, t_end=100.0):
        """events: list of (t_event, v_after, w_after) after the strike, sorted."""
        self.kd = kd; self.segs = []
        dt = self.STEP / FPS
        n = int(np.ceil((0 - t_start) / self.STEP))
        Xb, Vb = self._backward(np.asarray(x_strike, float), np.asarray(v_pre, float), dt, kd, np.zeros(3) if w_pre is None else np.asarray(w_pre), n)
        self.segs.append(dict(t0=-n * self.STEP, t1=0.0, X=Xb[::-1], V=Vb[::-1]))
        bounds = [0.0] + [e[0] for e in events] + [t_end]
        vels = [np.asarray(v_post, float)] + [np.asarray(e[1], float) for e in events]
        spins = [np.zeros(3) if w_post is None else np.asarray(w_post)] + [np.zeros(3) if e[2] is None else np.asarray(e[2]) for e in events]
        x = np.asarray(x_strike, float)
        for i in range(len(vels)):
            t0, t1 = bounds[i], bounds[i + 1]
            n = max(1, int(np.ceil((t1 - t0) / self.STEP)))
            X, V = rk4(x, vels[i], (t1 - t0) / n / FPS, kd, spins[i], n)
            self.segs.append(dict(t0=t0, t1=t1, X=X, V=V))
            x = X[-1]

    @staticmethod
    def _backward(x, v, dt, kd, w, n):
        X = [x]; V = [v]
        def acc(v): return G - kd * np.linalg.norm(v) * v + np.cross(w, v)
        for _ in range(n):            # RK4 with step -dt
            h = -dt
            k1v = acc(v); k1x = v
            k2v = acc(v + 0.5 * h * k1v); k2x = v + 0.5 * h * k1v
            k3v = acc(v + 0.5 * h * k2v); k3x = v + 0.5 * h * k2v
            k4v = acc(v + h * k3v); k4x = v + h * k3v
            x = x + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x); v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            X.append(x); V.append(v)
        return np.array(X), np.array(V)

    def seg_of(self, t):
        for s in self.segs:
            if t <= s["t1"] + 1e-9 and t >= s["t0"] - 1e-9: return s
        return self.segs[0] if t < self.segs[0]["t0"] else self.segs[-1]

    def state(self, t):
        s = self.seg_of(t); n = len(s["X"]) - 1
        u = np.clip((t - s["t0"]) / (s["t1"] - s["t0"]) * n, 0, n)
        i = min(int(u), n - 1); f = u - i
        return s["X"][i] * (1 - f) + s["X"][i + 1] * f, s["V"][i] * (1 - f) + s["V"][i + 1] * f

    def pos(self, ts): return np.array([self.state(t)[0] for t in np.atleast_1d(ts)])
    def vel(self, ts): return np.array([self.state(t)[1] for t in np.atleast_1d(ts)])
