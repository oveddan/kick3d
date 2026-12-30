"""Test that uses no body, camera or ball: how was the slow motion made? Reads only the video.

    uv run -q --with numpy --with scipy --with opencv-python-headless python experiments/checks/slowmo/pictures.py     # -> pictures.json

Per shot: (a) size of each picture-to-picture change, to find repeated pictures; (b) how well a picture is explained as a mix of its two neighbours, and whether that,
the change size or the sharpness beats at a fixed period (what blending or repeating a non-integer speed-up would leave); (c) brightness flicker of picture regions: stadium
lamps on 50 Hz mains pulse at 100 Hz, so pictures taken F times a second beat at 100/F cycles per picture. Real-time shots are the control.
"""
import json
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; VIDEO = HERE.parents[2] / "video/Nt8198a0acA/source.f616.mp4"
SHOTS = {"live": (330, 500), "high_wide": (1050, 1222), "behind": (1330, 1508), "side_slow": (2600, 2853), "pitch_level": (3104, 3348)}


def spectrum(x, w=None):
    """Amplitude at 0..0.5 cycles per picture after taking off a slow trend (cubic running fit), and each line's height over the local median."""
    from scipy.signal import savgol_filter
    x = np.asarray(x, float); d = (x - savgol_filter(x, 15, 3, axis=0)) * np.hanning(len(x))[(...,) + (None,) * (x.ndim - 1)]
    n = 4096; return np.arange(n // 2 + 1) / n, np.abs(np.fft.rfft(d, n, axis=0)) * 2 / (len(x) / 2)


def read(a, b):
    cap = cv2.VideoCapture(str(VIDEO)); cap.set(cv2.CAP_PROP_POS_FRAMES, a); out = []
    for _ in range(a, b): out.append(cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY))
    return out


def beats(g):
    """Largest line above 0.05 cycles per picture (over the median level) in: change size, share of mixing, position between neighbours, sharpness; and the smallest change against its neighbours."""
    n = len(g); d1 = np.array([np.abs(g[i + 1] - g[i])[60:].mean() for i in range(n - 1)]); al, ex = [], []
    for i in range(1, n - 1):
        u = (g[i + 1] - g[i - 1])[60:].ravel(); v = (g[i] - g[i - 1])[60:].ravel(); k = float(u @ v / (u @ u + 1e-9)); al.append(k); ex.append(1 - float(((v - k * u) ** 2).sum() / (v @ v + 1e-9)))
    sh = np.log([cv2.Laplacian(x, cv2.CV_32F).var() for x in g]); q = d1 / np.array([np.median(d1[max(0, i - 4):i + 5]) for i in range(n - 1)]); o = {}
    for k, x in dict(change=np.log(np.maximum(d1, 1e-3)), position=al, mixing=ex, sharpness=sh).items(): f, A = spectrum(x); ok = f > .16; o[k] = round(float(A[ok].max() / np.median(A[ok])), 1)
    return dict(lines_over_median=o, smallest_change=round(float(q.min()), 2), position_sd=round(float(np.std(al)), 3))


def controls(s):
    """What this test would show if the same pictures had been played at 0.30 or 0.36-0.40 of real speed from a 3x camera (0.9, 1.1, 1.2 camera pictures per shown picture), by repeating/skipping or by blending."""
    a, b = SHOTS[s]; g = [cv2.resize(x, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32) for x in read(a, min(b, a + 150))]; o = {"as broadcast": beats(g)}
    for sp, r in ((.30, .9), (.36, 1.08), (.40, 1.2), (.25, .75)):
        p = np.arange(0, len(g) - 1, r); o[f"{sp:.2f} by repeating or skipping"] = beats([g[int(round(x))] for x in p]); o[f"{sp:.2f} by blending"] = beats([((1 - x % 1) * g[int(x)] + (x % 1) * g[int(x) + 1]).astype(np.float32) for x in p])
    return o


def main():
    R = {}
    for s, (a, b) in SHOTS.items():
        G = read(a, b); g = [cv2.resize(x, (960, 540), interpolation=cv2.INTER_AREA).astype(np.float32) for x in G]; n = len(g)
        d1 = np.array([np.abs(g[i + 1] - g[i])[60:].mean() for i in range(n - 1)])
        # mix: best alpha in g[i] = (1-alpha) g[i-1] + alpha g[i+1]; share of the change it explains
        al, ex = [], []
        for i in range(1, n - 1):
            u = (g[i + 1] - g[i - 1])[60:].ravel(); v = (g[i] - g[i - 1])[60:].ravel(); k = float(u @ v / (u @ u + 1e-9)); al.append(k); ex.append(1 - float(((v - k * u) ** 2).sum() / (v @ v + 1e-9)))
        sharp = np.array([cv2.Laplacian(x, cv2.CV_32F).var() for x in g]); med = np.array([np.median(d1[max(0, i - 4):i + 5]) for i in range(n - 1)]); q = d1 / med
        blocks = np.array([cv2.resize(x, (16, 9), interpolation=cv2.INTER_AREA)[1:] for x in g]).reshape(n, -1); lb = np.log(blocks + 1)
        def line(x):
            f, A = spectrum(x); A = A if A.ndim == 1 else np.sqrt((A ** 2).mean(1)); ok = f > .12; i = int(np.argmax(A * ok)); return dict(cycles_per_picture=round(float(f[i]), 4), amplitude=float(A[i]), over_median=round(float(A[i] / np.median(A[ok])), 1), at_one_third_over_median=round(float(A[np.argmin(abs(f - 1 / 3))] / np.median(A[ok])), 1))
        R[s] = dict(frames=[a, b - 1], change_min=round(float(d1.min()), 2), change_median=round(float(np.median(d1)), 2), smallest_change_vs_neighbours=round(float(q.min()), 2), exact_repeats=int((d1 < .1).sum()), near_repeats_below_40pct=int((q < .4).sum()),
                    mix_alpha_median=round(float(np.median(al)), 3), mix_alpha_sd=round(float(np.std(al)), 3), mix_explains_median=round(float(np.median(ex)), 3), mix_explains_max=round(float(np.max(ex)), 3),
                    beat=dict(change=line(np.log(d1)), mix_alpha=line(al), mix_explains=line(ex), sharpness=line(np.log(sharp)), brightness_blocks=line(lb)))
        print(s, json.dumps(R[s], indent=None), flush=True)
    R["controls"] = {s: controls(s) for s in ("side_slow", "pitch_level")}
    for s, q in R["controls"].items():
        for k, v in q.items(): print(s, k, v)
    (HERE / "pictures.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__": main()
