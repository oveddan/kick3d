"""Whole-clip shot finder (no state): fingerprints of every frame in, list of shots out. Pasted after cut_common."""

try:  # when imported as a module (tests); inside the Workflow the shared source is pasted in front instead
    from cut_common import *  # noqa: F401,F403
except ImportError:
    pass


def find_shots(hist, grey, fps, hist_threshold=0.25, grey_threshold=0.07, min_shot_seconds=0.2, span_seconds=0.1,
               span_hist_threshold=0.45, span_grey_threshold=0.10, flash_seconds=0.1, blend_limit=0.45):
    """hist (N,512), grey (N,36,64). Returns (shots [[start, end, kind]], shot_index per frame). kind: start/cut/dissolve."""
    n = len(hist)
    s, min_len, flash = frames_for(span_seconds, fps, 3), frames_for(min_shot_seconds, fps, 3), frames_for(flash_seconds, fps, 2)
    step = np.zeros(n)
    if n > 1:
        step[1:] = np.minimum(hist_dist(hist[1:], hist[:-1]) / hist_threshold, grey_dist(grey[1:], grey[:-1]) / grey_threshold)
    hard = [int(i) for i in np.flatnonzero(step >= 1.0)]
    keep = []
    for i in hard:  # look ahead: a jump that jumps back within `flash` frames to the old picture is a flash, not a cut
        back = [j for j in hard if i < j <= i + flash and hist_dist(hist[i - 1], hist[j]) < 0.5 * hist_threshold]
        if not back and not any(k < i <= k + flash and hist_dist(hist[k - 1], hist[i]) < 0.5 * hist_threshold for k in hard if k < i):
            keep.append(i)
    cuts = [(i, "cut") for i in keep]
    if n > 2 * s:  # dissolves: both ends of a +-s window differ, the middle is a cross-fade, no hard cut inside it
        far = np.zeros(n)
        far[s:n - s] = np.minimum(hist_dist(hist[2 * s:], hist[:n - 2 * s]) / span_hist_threshold,
                                  grey_dist(grey[2 * s:], grey[:n - 2 * s]) / span_grey_threshold)
        for c in range(s, n - s):
            if far[c] >= 1.0 and far[c] == far[max(c - s, 0):c + s + 1].max() and far[c] > far[c - 1] - 1e-9 \
                    and not any(c - s < i <= c + s for i in hard) and blend_residual(grey, c, s) < blend_limit:
                cuts.append((c, "dissolve"))
    shots, last = [[0, n - 1, "start"]], 0
    for i, kind in sorted(cuts):
        if i - last >= min_len and n - i >= 1:
            shots[-1][1] = i - 1
            shots.append([i, n - 1, kind])
            last = i
    index = np.zeros(n, int)
    for k, (a, b, _) in enumerate(shots):
        index[a:b + 1] = k
    return shots, index.tolist()
