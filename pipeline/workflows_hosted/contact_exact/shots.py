"""The picked shots of the seven clips, their known contact frames, the live chain's answers, and exact frames of the videos. Read only."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE.parent)]
import clips  # noqa: E402  (pipeline/workflows_hosted/clips.py; it also finds pipeline/live/)
import av  # noqa: E402
from compare_shots import truth  # noqa: E402
from video import Video  # noqa: E402  (pipeline/live/video.py)

OUT = HERE / "out"
WEAK = {"bellingham": "yfbTTmvIGG0", "vinicius": "PfofPAS4M2I"}       # pipeline/step1/testset: one AI by eye, +/-6, many "unsure"
# what the questions and numbers were chosen on; every other shot was only scored
TUNED_ON = {("pulisic", n) for n in range(99)} | {("seriea", n) for n in range(0, 99, 2)}


def known(clip):
    if clip in WEAK:
        return [s["contact_frame"] for s in json.loads((clips.ROOT / "step1/testset" / (WEAK[clip] + ".json")).read_text())["shots"] if s.get("contact_frame") is not None]
    return truth(clip)


def shots(clip):
    """[{clip, n, a, b, fps, truth, live, about, coarse}] for every shot the live run picked"""
    d, ev = clips.prepare(clip), clips.events(clip)
    pick = {e["shot"]: e.get("description") for e in ev if e["step"] == "pick" and e["picked"]}
    live = {e["shot"]: e["frame"] for e in clips.events(clip, True) if e["step"] == "contact"}
    out = []
    for n in sorted(pick):
        s = d["shots"][n]
        kept = json.loads((clips.OUT / "shots" / ("%s_%d.json" % (clip, n))).read_text())
        out.append(dict(clip=clip, n=n, a=s["start"], b=s["end"], fps=d["fps"], truth=next((t for t in known(clip) if s["start"] <= t <= s["end"]), None), live=live.get(n), about=pick[n], coarse=kept["chat_frame"]))
    return out


_films = {}


def film(clip):
    """pipeline/live/video.py's exact reader. Its list of time stamps is read from the packets, without decoding."""
    if clip not in _films:
        v = Video(clips.ROOT.parent / "video" / clips.FILM[clip])
        with av.open(v.path) as c:
            v.pts = sorted(p.pts for p in c.demux(video=0) if p.pts is not None)
        _films[clip] = v
    return _films[clip]
