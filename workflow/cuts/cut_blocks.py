"""run functions of the two whole-clip blocks (pasted after cut_common and cut_clip by build_cut_workflow.py)."""

try:  # when imported as a module (tests); inside the Workflow the shared source is pasted in front instead
    from cut_common import *  # noqa: F401,F403
except ImportError:
    pass
try:
    from cut_clip import find_shots  # noqa: F401
except ImportError:
    pass


def run_cut_detector_batch(self, images, hist_threshold=0.25, grey_threshold=0.07, min_shot_seconds=0.2,
                           span_seconds=0.1, span_hist_threshold=0.45, span_grey_threshold=0.10, fps=25.0):
    """Whole clip in ONE call, ONE result. Manifest: accepts_batch_input=True and output_dimensionality_offset=-1; with
    that offset the engine hands run() a Batch holding one Batch of all the frames, hence images[0]."""
    clip = list(images[0])
    fp = [fingerprint(im.numpy_image) for im in clip]
    shots, index = find_shots(np.array([h for h, _ in fp]), np.array([g for _, g in fp]), fps, hist_threshold, grey_threshold,
                              min_shot_seconds, span_seconds, span_hist_threshold, span_grey_threshold)
    return {"shots": shots, "shot_index": index, "n_frames": len(clip)}


def run_cut_detector_accumulate(self, image, hist_threshold=0.25, grey_threshold=0.07, min_shot_seconds=0.2,
                                span_seconds=0.1, span_hist_threshold=0.45, span_grey_threshold=0.10):
    """House pattern (state per video_identifier) but emits nothing until the last frame of a video FILE
    (comes_from_video_file and frame_number >= total_frames), then the whole clip's shots with look-ahead applied."""
    st, fps = video_state(self, image, lambda: {"hist": [], "grey": []})
    md = image.video_metadata
    h, g = fingerprint(image.numpy_image)
    st["hist"].append(h)
    st["grey"].append(g)
    last = bool(getattr(md, "comes_from_video_file", False) and getattr(md, "total_frames", None)
                and md.frame_number >= md.total_frames)
    if not last:
        return {"done": False, "shots": [], "shot_index": [], "frames_seen": len(st["hist"])}
    shots, index = find_shots(np.array(st["hist"]), np.array(st["grey"]), fps or 25.0, hist_threshold, grey_threshold,
                              min_shot_seconds, span_seconds, span_hist_threshold, span_grey_threshold)
    st["hist"], st["grey"] = [], []
    return {"done": True, "shots": shots, "shot_index": index, "frames_seen": len(index)}
