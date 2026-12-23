"""Cut finder for a RUN OF NEIGHBOURING FRAMES, no memory between calls. Pasted after workflow/cuts/cut_common.py by build.py.

A long video is sent as overlapping runs. Each call judges only its own core frames [core_start, core_end) and uses the
overlap on both sides as context, so the runs together give the same answer as one call with the whole video.
Same tests as find_shots in workflow/cuts/cut_clip.py; only the minimum-shot-length rule is left out, because it needs
the previous accepted cut, which may be in another run (run_cloud.py applies it: merge()).
"""

try:  # when imported as a module; inside the Workflow the shared source is pasted in front instead
    from cut_common import *  # noqa: F401,F403
except ImportError:
    pass


def candidates(hist, grey, fps, hist_threshold, grey_threshold, span_seconds, span_hist_threshold, span_grey_threshold,
               flash_seconds=0.1, blend_limit=0.45):
    """-> ([[frame, kind]], change score per frame; 1.0 is the cut threshold)."""
    n, s, flash = len(hist), frames_for(span_seconds, fps, 3), frames_for(flash_seconds, fps, 2)
    step = np.zeros(n)
    if n > 1:
        step[1:] = np.minimum(hist_dist(hist[1:], hist[:-1]) / hist_threshold, grey_dist(grey[1:], grey[:-1]) / grey_threshold)
    hard = [int(i) for i in np.flatnonzero(step >= 1.0)]

    def returns(i, j):  # frame j is back at the picture before the jump at i
        return hist_dist(hist[i - 1], hist[j]) < 0.5 * hist_threshold

    found = [[i, "cut"] for i in hard if not any((i < j <= i + flash and returns(i, j)) or (j < i <= j + flash and returns(j, i))
                                                 for j in hard)]
    if n > 2 * s:
        far = np.zeros(n)
        far[s:n - s] = np.minimum(hist_dist(hist[2 * s:], hist[:n - 2 * s]) / span_hist_threshold,
                                  grey_dist(grey[2 * s:], grey[:n - 2 * s]) / span_grey_threshold)
        for c in range(s, n - s):
            if far[c] >= 1.0 and far[c] == far[max(c - s, 0):c + s + 1].max() and far[c] > far[c - 1] - 1e-9 \
                    and not any(c - s < i <= c + s for i in hard) and blend_residual(grey, c, s) < blend_limit:
                found.append([c, "dissolve"])
    return sorted(found), step


def run_cut_chunk(self, images, first_frame=0, core_start=0, core_end=-1, fps=0, hist_threshold=0.25, grey_threshold=0.07,
                  span_seconds=0.1, span_hist_threshold=0.45, span_grey_threshold=0.10, min_shot_seconds=0.2):
    """One call with all frames of the run (images[0]: see workflow/cuts/README.md), one result, video frame numbers.
    fps 0: taken from the frames' video_metadata. `shots` is final only when the run is the whole video."""
    fps = fps or images[0][0].video_metadata.fps
    fp = [fingerprint(im.numpy_image) for im in images[0]]
    found, step = candidates(np.array([h for h, _ in fp]), np.array([g for _, g in fp]), fps, hist_threshold, grey_threshold,
                             span_seconds, span_hist_threshold, span_grey_threshold)
    end = first_frame + len(fp) if core_end < 0 else core_end
    core = [[first_frame + i, kind] for i, kind in found if core_start <= first_frame + i < end]
    starts = [[core_start, "start"]]
    for i, kind in core:
        if i - starts[-1][0] >= frames_for(min_shot_seconds, fps, 3):
            starts.append([i, kind])
    ends = [i - 1 for i, _ in starts[1:]] + [end - 1]
    return {"candidates": core, "shots": [[i, last, kind] for (i, kind), last in zip(starts, ends)],
            "change_scores": [round(float(x), 3) for x in step[core_start - first_frame:end - first_frame]], "n_frames": len(fp)}
