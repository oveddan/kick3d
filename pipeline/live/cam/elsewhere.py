"""A refused contact frame: find the camera elsewhere in the same shot, where more paint is in view, and carry it to the contact frame.

offsets(...)          which other frames of the shot are looked at.
paint_named(answer)   how many different markings the two networks name in one frame: the frames with the most are solved (solve.py, as ever).
place(answers)        a broadcast camera stands still, so every frame of a shot must give the same place. A camera is kept if it passes judge.py on its own
                      frame, or if AGREE frames that look different ways put it in the same place.
carry(greys, camera)  follows the background to the contact frame (ptz_track.py), first with its own limits, then with wider ones for a blurred pan.
settle(...)           after a carry with the wider limits: turn and zoom pulled onto the paint of the contact picture, and whether it may be used.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parents[1])) if p not in sys.path]

APART, OUT = 1 / 3, 2.5         # seconds between the frames looked at, and how far from contact
LEAST_NAMED, SOLVED = 3, 5      # a frame needs this many named markings; at most this many frames are solved
LEAST_SCORE = 0.5               # solve.ALT_SCORE: a camera that explains its picture worse than this has no say about the place
MARKINGS = 3                    # after a blurred pan: turn and zoom are 4 unknowns and a line gives 2 equations, so 2 markings always fit and prove nothing
AGREE = 3                       # frames that must put the camera in the same place
OTHER_VIEW = 60                 # px: two frames look different ways if the picture has moved by more than this
WIDE = dict(agree=3.0, worst=3.0, share=0.2)     # tracking limits for a blurred pan. A camera that needed them must be confirmed at contact
PULLS = (60, 25, 10)            # px: how far paint is looked for at contact after such a carry, from rough to fine


def offsets(frame, shot, fps):
    n = int(OUT / APART)
    fs = [frame + round(k * APART * fps) for k in range(-n, n + 1) if k]
    return [f for f in fs if shot[0] + 2 <= f <= shot[1] - 2]


def paint_named(answer):
    import learned_solve as B
    return max(len(B.named(answer, side, .3)[1]) for side in "LR")


def best(answers, frame):
    """answers: {frame number: the networks' answer} -> the frame numbers worth solving, best first."""
    named = {f: paint_named(a) for f, a in answers.items()}
    return sorted((f for f in named if named[f] >= LEAST_NAMED), key=lambda f: (-named[f], abs(f - frame)))[:SOLVED]


def place(solved, frame):
    """solved: {frame number: answer of solve.solve} -> (frame number to start from, why) or (None, why)."""
    import ptz_track as track
    from judge import LIMITS
    passed = [f for f, r in solved.items() if r["accepted"]]
    if passed:
        return min(passed, key=lambda f: abs(f - frame)), "passes every check on its own frame"
    cams = {f: track.from_json(r["found"]) for f, r in solved.items() if r.get("found") and r["score"] >= LEAST_SCORE}

    def same_view(f, g):
        return track.moved(cams[f], turned_at(cams[f], cams[g])) < OTHER_VIEW
    most = 0
    for f in sorted(cams, key=lambda f: abs(f - frame)):
        near, same = LIMITS["sd"] * np.linalg.norm(cams[f].position - [8, 0, 0]), [f]
        for g in cams:
            if np.linalg.norm(cams[g].position - cams[f].position) < near and not any(same_view(h, g) for h in same):
                same.append(g)
        most = max(most, len(same))
        if len(same) >= AGREE:
            return f, "%d frames that look different ways put the camera in the same place" % len(same)
    return None, "no other frame of the shot passes, and no %d of them agree on where the camera stands (at most %d)" % (AGREE, most)


def turned_at(a, b):
    """Camera b moved to a's place: what is left between the two is turn and zoom."""
    from pitchcam.ptz import image_kd, ptz_camera
    return ptz_camera(a.position, b.rotation, b.focal, b.size, image_kd(b))


def greys(video, start, end):
    """Every picture from `start` to `end` (either way round), grey, 1920x1080. Read in pieces: in colour they would fill the memory."""
    import cv2
    step, out = (1 if end >= start else -1), {}
    ks = list(range(min(start, end), max(start, end) + 1))
    for i in range(0, len(ks), 40):
        for f, im in video.grab(ks[i:i + 40]).items():
            im = im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
            out[f] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return [out[f] for f in range(start, end + step, step)]


def carry(pictures, camera):
    """pictures: from the solved frame to the contact frame (greys). -> (camera or None, tight, why not)"""
    import ptz_track as track
    start = track.from_json(camera)
    for tight, limits in ((True, {}), (False, WIDE)):
        cams, _, why = track.follow(pictures, start, **limits)
        if not why:
            return track.to_json(cams[-1]), tight, None
    return None, False, "%s (%d of %d pictures followed)" % (why, len(cams) - 1, len(pictures) - 1)


def settle(im, camera):
    """Runs in a camera worker, only for a camera carried with the wide limits: its place is known, its turn and zoom are pulled onto the paint of the
    contact picture. -> dict(accepted, camera, why, markings, pull_px). At least MARKINGS must be there, and the share of paint judge.py asks for."""
    import solve
    solve.warm()
    import cv2
    from scipy.optimize import least_squares
    import assign as A
    import judge as J
    import paint
    import ptz_track as track
    if im.shape[:2] != (1080, 1920):
        im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    ev = A.Evidence(im)
    cam0 = cam = track.from_json(camera)

    def pull(cam, feats):
        def res(x):
            c = track.turned(cam, x)
            return np.concatenate([A.S.feat_res(c, feats), np.nan_to_num((track.transfer(cam0, c, track.GRID) - track.GRID).ravel(), nan=1e3) * 0.02])
        return track.turned(cam, least_squares(res, np.zeros(4), x_scale=[1e-3] * 4, loss="soft_l1", f_scale=2.0, max_nfev=40).x)
    feats = {}
    for reach in PULLS:
        feats = {n: p[:: 1 + len(p) // 60] for n, p in A.name_lines(ev, cam, reach).items()}
        if len(feats) >= 2:
            cam = pull(cam, feats)
    snapped = solve.confirm(ev, dict(cam=cam))["feats"]
    if len(snapped) >= 2:
        cam, feats = pull(cam, snapped), snapped
    paint_share, moved, why = A.score(ev, cam, 5.0)["P"], track.moved(cam0, cam), []
    if len(feats) < MARKINGS:
        why.append("carried through a blurred pan, and only %d markings at contact to confirm it" % len(feats))
    elif paint_share < J.LIMITS["P"]:
        why.append("carried through a blurred pan, and only %.0f%% of the visible template is on paint at contact" % (100 * paint_share))
    return dict(accepted=not why, camera=track.to_json(cam), why=why, markings=len(feats), pull_px=round(moved, 1))


def find(video, shot, frame, picture, own, look, solve_one, settle_one, stop=lambda: False, ask=lambda f, *a: f(*a)):
    """The whole step for one shot. own: the learned solver's answer for the contact frame. look(picture) -> the networks' answer;
    solve_one(picture, answer) and settle_one(picture, camera) -> a future of solve.solve / settle. stop(): true if the camera is not needed any more.
    ask(f, ...): where best and place run. They load the solver, whose `common` clashes with pipeline/step1/pick's in the runner's own process: run.py --other-frames gives a worker.
    -> dict(accepted, camera, score, why, solved_at (frames from contact), place (why its place is believed), tried,
    markings and on_paint as solve.about_markings gives them, of the frame it was solved in,
    and seen: the networks' answer there, None for the contact frame)"""
    fs = offsets(frame, shot, video.fps)
    pictures = video.grab(fs) if fs else {}
    answers = {f: look(im) for f, im in pictures.items() if not stop()}
    no = dict(accepted=False, camera=None, score=None, solved_at=None, place=None)
    if stop():
        return dict(no, why=["not needed"], tried=[])
    jobs = {f: solve_one(pictures[f], answers[f]) for f in ask(best, answers, frame)}
    solved = {frame: own, **{f: j.result() for f, j in jobs.items()}}
    tried = [dict(frame=f, kind="learned", score=r["score"], why=r["why"], seconds=r["seconds"]) for f, r in solved.items() if f != frame]
    f, why = ask(place, solved, frame)
    if f is None or stop():
        return dict(no, why=[why], tried=tried)
    start, score, about = solved[f]["found"], solved[f]["score"], dict(solved_at=f - frame, place=why)
    about.update({k: solved[f][k] for k in ("markings", "on_paint") if k in solved[f]}, seen=answers.get(f))         # where they were found: in frame f
    camera, tight, lost = (start, True, None) if f == frame else carry(greys(video, f, frame), start)
    if lost:
        return dict(no, why=["the camera found %+d frames away could not be followed to contact: %s" % (f - frame, lost)], tried=tried)
    if not tight:
        r = settle_one(picture, camera).result()
        if not r["accepted"]:
            return dict(no, why=r["why"], tried=tried)
        camera = r["camera"]
    return dict(accepted=True, camera=camera, score=score, why=[], tried=tried, **about)
