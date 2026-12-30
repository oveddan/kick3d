"""The stored runs of the seven clips: which pictures, boxes and cameras both sides are given. Read only."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "live"), str(ROOT.parent / "tools/keyhelper")]
NAME = {"yamal": "Lamine Yamal", "pulisic": "Pulisic", "ronaldo": "Ronaldo", "seriea": "Serie A", "bellingham": "Bellingham", "debruyne": "De Bruyne", "vinicius": "Vinícius"}
# where the run's pictures and boxes are; its cameras come from the later body-after run (Yamal: the same run)
RUN = {"yamal": "cam-check-yamal", "pulisic": "all-clips/pulisic", "ronaldo": "all-clips/ronaldo", **{n: "all-clips/%s-clean" % n for n in ("seriea", "bellingham", "debruyne", "vinicius")}}


def folder(clip):
    return ROOT / "live/out" / RUN[clip]


def events(clip, after=False):
    p = ROOT / "live/out/cam-diagnosis/body-after" / clip if after and clip != "yamal" else folder(clip)
    return [json.loads(x) for x in (p / "events.jsonl").read_text().splitlines()]


def views(clip):
    """[{shot, frame, path, box, size, camera, score}] for every shot with a contact frame; camera is None where none was accepted."""
    import cv2
    import joints
    ev = events(clip)
    cuts = [e for e in ev if e["step"] == "cuts"][-1]
    contact = {e["shot"]: e["frame"] for e in ev if e["step"] == "contact"}
    cameras = {e["shot"]: e for e in events(clip, True) if e["step"] == "camera" and e["accepted"] and e["frame"] == contact.get(e["shot"])}
    out = []
    for shot, frame in sorted(contact.items()):
        path = folder(clip) / ("contact_%d.jpg" % shot)
        if frame is None or not path.is_file():
            continue
        h, w = cv2.imread(str(path)).shape[:2]
        trace = json.loads((folder(clip) / ("trace_%d.json" % shot)).read_text())
        c = cameras.get(shot, {})
        out.append(dict(clip=clip, shot=shot, frame=frame, path=path, size=(w, h), box=joints.box_at(trace, cuts["shots"][shot], frame, cuts["fps"], (w, h)), camera=c.get("camera"), score=c.get("score")))
    return out


FILM = {"yamal": "7fq5-PfVlCg/source.f299.mp4", "pulisic": "pulisic-bicycle-kick.mp4", "ronaldo": "Nt8198a0acA/source.f616.mp4", "seriea": "4ow3pfN9g88/source.mp4", "bellingham": "yfbTTmvIGG0/source.mp4", "debruyne": "RNVDMLhgVbk/source.f137.mp4", "vinicius": "PfofPAS4M2I/source.mp4"}
SPREAD, SAMPLE = 36, 5      # tiles of the coarse sheet; frames of a shot whose green and lines the picker's rule measures


def coarse_frames(a, b):
    """As pipeline/live/contact.py's v2 method spreads them."""
    return [a + int((b - a + 1) * (k + 0.5) / SPREAD) for k in range(SPREAD)]


def prepare(clip, ranges=None, fps=None, kept=None):
    """Given ranges (shots found by the cuts Workflow) it uses those and also draws the six-tile sheets; without, the stored run's shots.
    One pass over the video for what the pick and contact Workflows are fed -> {fps, shots}. Writes a 36-tile sheet a shot; the six-tile sheets are the ones the live run kept."""
    import cv2
    import numpy as np
    sys.path.append(str(ROOT / "step1/pick"))
    import contact_sheets as cs
    fresh, kept = ranges is not None, (kept or OUT / "sheets" / clip) / "shots.json"
    if kept.is_file() and not fresh:
        return json.loads(kept.read_text())
    kept.parent.mkdir(parents=True, exist_ok=True)
    if not fresh:
        cuts = [e for e in events(clip) if e["step"] == "cuts"][-1]
        ranges, fps = [(int(s[0]), int(s[1])) for s in cuts["shots"]], cuts["fps"]
    six = [cs.spread(a, b, cs.TILES) if fresh else [] for a, b in ranges]
    seen = {f: None for t in six for f in t}
    tiles, sample = [coarse_frames(a, b) for a, b in ranges], [cs.spread(a, b, SAMPLE) for a, b in ranges]
    small, measured = {f: None for t in tiles for f in t}, {f: None for t in sample for f in t}
    cap, i = cv2.VideoCapture(str(ROOT.parent / "video" / FILM[clip])), 0
    while cap.grab():
        if i in small or i in measured or i in seen:
            f = cap.retrieve()[1]
            if i in small:
                small[i] = cv2.resize(f, (476, 266), interpolation=cv2.INTER_AREA)
            if i in measured or i in seen:
                f = cv2.resize(f, (960, round(f.shape[0] * 960 / f.shape[1])), interpolation=cv2.INTER_AREA)
                if i in seen:
                    seen[i] = f
                if i in measured:
                    measured[i] = (float((cs.green_mask(f) > 0).mean()), cs.pitch_lines(f))
        i += 1
    shots = []
    for n, ((a, b), t, s) in enumerate(zip(ranges, tiles, sample)):
        drawn = []
        for k, f in enumerate(t):
            p = small[f].copy()
            cv2.rectangle(p, (0, 0), (44, 24), (0, 0, 0), -1)
            cv2.putText(p, str(k + 1), (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
            drawn.append(cv2.copyMakeBorder(p, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        cv2.imwrite(str(kept.parent / ("coarse_%d.jpg" % n)), np.vstack([np.hstack(drawn[j:j + 6]) for j in range(0, SPREAD, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if fresh:
            cv2.imwrite(str(kept.parent / ("shot_%d.jpg" % n)), cs.grid([cs.tile(seen[f], cs.TILE_W, "tile %d  frame %d" % (k + 1, f)) for k, f in enumerate(six[n])], 2), [cv2.IMWRITE_JPEG_QUALITY, 85])
        lines = sorted(measured[f][1] for f in s)
        shots.append(dict(n=n, start=a, end=b, seconds=round((b - a + 1) / fps, 2), green=sum(measured[f][0] for f in s) / len(s), line_length=float(sorted(x[1] for x in lines)[len(lines) // 2]), frames=t))
    out = dict(fps=fps, shots=shots)
    kept.write_text(json.dumps(out))
    return out
