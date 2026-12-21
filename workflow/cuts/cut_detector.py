"""Frame-by-frame cut detector, in the house pattern of Roboflow's video blocks (byte_tracker v3, frame_delay): one state per
video_identifier on self, fps from the frame's video_metadata, state restarts when frame_number goes backwards.

A frame is a cut when BOTH its colour histogram and grey picture jumped (histogram alone fires on lighting, grey alone on
pans): against the previous frame (hard cut), or, for a dissolve, against the frame 2*span back with the frames between
passing the cross-fade test. Seconds in the parameters are turned into frames with the video's fps. Pasted after cut_common.
"""

try:  # when imported as a module (tests); inside the Workflow the shared source is pasted in front instead
    from cut_common import *  # noqa: F401,F403
except ImportError:
    pass


def run_cut_detector(self, image, hist_threshold=0.25, grey_threshold=0.07, min_shot_seconds=0.2, span_seconds=0.1,
                     span_hist_threshold=0.45, span_grey_threshold=0.10, blend_limit=0.45):
    st, fps = video_state(self, image, lambda: {"past": [], "shot": 0, "length": 0})
    s, min_len = frames_for(span_seconds, fps, 3), frames_for(min_shot_seconds, fps, 3)
    cur = fingerprint(image.numpy_image)
    score = 0.0
    if st["past"]:
        score = min(float(hist_dist(cur[0], st["past"][-1][0])) / hist_threshold,
                    float(grey_dist(cur[1], st["past"][-1][1])) / grey_threshold)
    kind = "cut"
    if score < 1.0 and len(st["past"]) >= 2 * s and st["length"] >= 4 * s:  # dissolve over the last 2*span frames; wait out one that just fired
        old = st["past"][-2 * s]
        far = min(float(hist_dist(cur[0], old[0])) / span_hist_threshold, float(grey_dist(cur[1], old[1])) / span_grey_threshold)
        window = np.array([g for _, g in st["past"][-2 * s:]] + [cur[1]])
        resid = blend_residual(window, s, s) if far >= 1.0 else 9
        if far >= 1.0 and resid < blend_limit:
            score, kind = far, "dissolve"
        else:
            score = max(score, 0.0) if far < 1.0 else min(score, 0.99)
    is_cut = (not st["fresh"]) and score >= 1.0 and st["length"] >= min_len
    if is_cut:
        st["shot"], st["length"] = st["shot"] + 1, 0
    st["length"] += 1
    st["past"] = (st["past"] + [cur])[-(2 * s):]
    return {"shot_index": st["shot"], "is_cut": bool(is_cut), "frames_in_shot": st["length"], "change_score": float(score),
            "cut_kind": kind if is_cut else ""}
