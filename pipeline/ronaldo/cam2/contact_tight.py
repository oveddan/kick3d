"""When is contact in the tight shot? His joints marked by eye in six frames, against the body fitted to the OTHER five shots, new pitch-level cameras (pipeline/ronaldo/auto/fit/body.json,
where t = 0 is contact) seen through the new tight cameras: find the frame number and the playing speed that lay the body on him."""
import json
from solve2 import *  # noqa: F401,F403
from flow2 import ROOT
EYE = {1734: dict(left_ankle=(1027, 54), left_toe=(1056, 46)), 1736: dict(left_ankle=(1084, 236), left_toe=(1136, 236), left_knee=(1083, 132), head=(808, 21)),
       1738: dict(left_ankle=(1151, 347), left_toe=(1205, 407), left_knee=(1173, 246), head=(887, 107)), 1740: dict(left_ankle=(1300, 422), left_toe=(1386, 436), left_knee=(1282, 326), right_ankle=(1014, 19), head=(1004, 190)),
       1742: dict(right_toe=(1047, 105), right_ankle=(1097, 155), right_knee=(1136, 287), left_ankle=(1436, 448)), 1744: dict(right_toe=(1191, 244), right_ankle=(1241, 326), right_knee=(1245, 423))}
B = json.loads((ROOT / "ronaldo/auto/fit/body.json").read_text()); X = np.array(B["xyz"]); T_ = np.array(B["t"]); I = {n: i for i, n in enumerate(B["joints"])}
C = {int(k): UJ(v["camera"]) for k, v in json.loads((HERE / "work/tight_final.json").read_text())["frames"].items()}


def errs(f0, rate, without=None):
    out = []
    for f, m in EYE.items():
        if f == without: continue
        t = (f - f0) / 25 * rate
        for n, p in m.items():
            x = np.array([np.interp(t, T_, X[:, I[n], j]) for j in range(3)]); out.append((f, n, *(C[f].project(x[None])[0] - p), C[f].focal * 1.87 / 75))
    return out


def best_frame(cap=.3, without=None): return min((np.minimum([np.hypot(e[2], e[3]) / e[4] for e in errs(f0, 1.0, without)], cap).mean(), f0) for f0 in np.arange(1728, 1742, .1))[1]


if __name__ == "__main__":
    for rate in (1.0, None):
        best = min(((np.minimum([np.hypot(e[2], e[3]) / e[4] for e in errs(f0, r)], .3).mean(), f0, r) for f0 in np.arange(1728, 1742, .1) for r in ([1.0] if rate else (.33, .5, .75, .9, 1., 1.1, 1.25))))
        print("rate", "free" if rate is None else rate, "-> contact at frame %.1f, speed %.2f, mean error %.1f %% of his height" % (best[1], best[2], best[0] * 100))
    for f0 in (1732, 1734, 1735, 1736, 1737, 1738): print(f0, round(np.mean([np.hypot(e[2], e[3]) / e[4] for e in errs(f0, 1.0)]) * 100, 1), end="  ")
    print("\nhow firm is that frame? no cap on the errors: %.1f; leaving out one marked frame at a time:" % best_frame(np.inf), {f: round(float(best_frame(without=f)), 1) for f in EYE})
    for e in errs(best[1], best[2]): print(e[0], e[1], np.round(e[2:4]), f"{np.hypot(e[2], e[3]) / e[4]:.1%}")
