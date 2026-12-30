"""pipeline/workflow/.venv/bin/python -B app/explorer/build_contact.py   -> app/explorer/contact.html, the page "How do we know the contact time?"

Fills contact.template.html from stored evidence of the hosted contact test (pipeline/workflows_hosted/contact_exact/: results.json, out/) and pictures cut now from
the videos. Asks no model, uses no network. The pictures are inside the page, because serve_live.py serves no picture files; so the page holds footage and
is not in git. Every number on the page is worked out here.
"""
import base64
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXACT = ROOT / "pipeline/workflows_hosted/contact_exact"
sys.dont_write_bytecode = True
sys.path.insert(0, str(EXACT))
import shots  # noqa: E402  (first: it sets the paths)
import cv2  # noqa: E402
import designs  # noqa: E402
import numpy as np  # noqa: E402
import pictures as P  # noqa: E402

NEAR, SURE = 2, 0.9                 # "agrees" is within this many frames; "high" stated confidence, for the count in the first sentences
EXAMPLE = ("yamal", 3)              # chosen beforehand as the fresh test clip; no contact question or number was chosen on it
MOTION = ROOT / "pipeline/live/out/cam-check-yamal/events.jsonl"      # the stored laptop 3D run of the same clip
WORST, N = 3, designs.N
LABELS = {"yamal": "AI by eye, before the code existed", "pulisic": "by eye", "ronaldo": "AI by eye, from every frame", "seriea": "AI by eye, from every frame",
          "bellingham": "weak: AI by eye, give or take 6 frames, many marked unsure", "vinicius": "weak: AI by eye, give or take 6 frames, many marked unsure", "debruyne": "none"}      # pipeline/live/all_clips.md, "What the truth is"


def data_url(b):
    return "data:image/jpeg;base64," + base64.b64encode(b).decode()


def jpg(picture, width=None, quality=82):
    if width and picture.shape[1] > width:
        picture = cv2.resize(picture, (width, round(picture.shape[0] * width / picture.shape[1])), interpolation=cv2.INTER_AREA)
    return data_url(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes())


def spread(n, k):
    """as blocks/exact.py"""
    return sorted({round((n - 1) * i / (k - 1)) for i in range(k)})


def stretch(s, stored):
    """the frames that were sent, as run_exact.py chose them"""
    clip = lambda f: int(min(max(round(f), s["a"]), s["b"]))      # noqa: E731
    out = list(range(clip(s["coarse"] - designs.BACK * s["fps"]), clip(s["coarse"] + designs.AHEAD * s["fps"]) + 1))
    assert len(out) == stored["frames"], (s["clip"], s["n"])
    return out


def sheet_path(s, name):
    return shots.OUT / "exact" / ("%s_%d_%s.jpg" % (s["clip"], s["n"], name))


def tiles(sheet):
    return [sheet[r * 270 + 2:r * 270 + 268, c * 480 + 2:c * 480 + 478] for r in range(sheet.shape[0] // 270) for c in range(4)]


def last_tiles(s, numbers, chosen):
    """Frame numbers of the 24 tiles of the stored last sheet. They were not written down: the sheet is matched against the video. The best start must also
    be one the method can produce (blocks/exact.py `_last`), or this stops."""
    n, grey = len(numbers), lambda p: cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    T, at = [grey(t) for t in tiles(cv2.imread(str(sheet_path(s, "last_sheet"))))][:min(N, n)], numbers.index(chosen)
    lo, hi = max(0, at - N + 1), min(max(n - N, 0), at)
    G = {f: grey(p) for f, p in shots.film(s["clip"]).grab(numbers[lo:hi + N], 1280).items()}
    sift, found = cv2.SIFT_create(1500), []
    points = [sift.detectAndCompute(G[f], None) for f in list(G)[::6]]
    for t in T[::3]:                # how much the crop was enlarged
        a = sift.detectAndCompute(t, None)
        for b in points:
            pairs = [q[0] for q in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if len(q) == 2 and q[0].distance < 0.75 * q[1].distance] if a[1] is not None and b[1] is not None else []
            if len(pairs) >= 12:
                M, ok = cv2.estimateAffinePartial2D(np.float32([a[0][x.queryIdx].pt for x in pairs]), np.float32([b[0][x.trainIdx].pt for x in pairs]))
                if M is not None and ok.sum() >= 10:
                    found.append((int(ok.sum()), float(np.hypot(M[0, 0], M[1, 0]))))
    scale = float(np.median([x for _, x in sorted(found, reverse=True)[:9]]))
    small = {f: cv2.resize(p, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA if scale > 1 else cv2.INTER_CUBIC) for f, p in G.items()}
    like = lambda t, p: float(cv2.matchTemplate(p, t[28:-6, 8:-8], cv2.TM_CCOEFF_NORMED).max())      # noqa: E731  (without the tile's number)
    score = {f: float(np.mean([like(t, small[numbers[f + k]]) for k, t in enumerate(T)])) for f in range(lo, hi + 1)}
    first = max(score, key=score.get)
    able = {max(min(p - round(N * 0.55), n - N), 0): p for p in spread(n, N)}
    assert first in able and score[first] > 0.9, (s["clip"], s["n"], first, score)
    print("last sheet of %s %d: frames %d to %d, likeness %.3f, next best %.3f" % (s["clip"], s["n"], numbers[first], numbers[first + len(T) - 1], score[first], sorted(score.values())[-2] if len(score) > 1 else 0))
    return numbers[first:first + len(T)], numbers[able[first]]


def kind(frame, reference):
    return "none" if frame is None else "near" if abs(frame - reference) <= NEAR else "far"


def count(rows, way="one_request"):
    known = [kind(r[way], r["truth"]) for r in rows if r["truth"] is not None]
    return {k: known.count(k) for k in ("near", "far", "none")}


R = json.loads((EXACT / "results.json").read_text())
S = {(s["clip"], s["n"]): s for c in shots.clips.NAME for s in shots.shots(c)}
STORED = {k: json.loads((shots.OUT / "exact" / ("%s_%d.json" % k)).read_text()) for k in S}
assert len(R) == len(S) and all(STORED[r["clip"], r["n"]]["frame"] == r["one_request"] and STORED[r["clip"], r["n"]]["confidence"] == r["confidence"] for r in R)
of = {c: [r for r in R if r["clip"] == c] for c in shots.clips.NAME}
strong = [r for r in R if not r["weak"] and r["truth"] is not None]

# the scorecard, checked against the table in the README
readme = (EXACT / "README.md").read_text()
clips_out = []
for c, rows in of.items():
    a, laptop, cells = count(rows), count(rows, "live"), re.search(r"^\| %s[^|]*\|(.*)\|$" % shots.clips.NAME[c], readme, re.M)[1].split("|")
    known = sum(a.values())
    for got, cell in ((a, cells[3]), (laptop, cells[0])):
        said = re.findall(r"(\d+)/(\d+)", cell)
        assert not known or (int(said[-1][0]), int(said[-1][1])) == (got["near"], known), (c, got, cell)
    clips_out.append(dict(clip=c, name=shots.clips.NAME[c], group="none" if not known else "weak" if rows[0]["weak"] else "strong", shots=len(rows), known=known, given=sum(r["one_request"] is not None for r in rows), hosted=a, laptop=laptop,
                          squares=[kind(r["one_request"], r["truth"]) for r in rows if r["truth"] is not None], label=LABELS[c], fps=round(S[c, rows[0]["n"]]["fps"], 2), tuned=sum(r["tuned_on"] for r in rows)))
clips_out.sort(key=lambda c: ("strong", "weak", "none").index(c["group"]))
total = dict(known=len(strong), hosted=count(strong), laptop=count(strong, "live"))
far = [r for r in strong if kind(r["one_request"], r["truth"]) == "far"]
fresh, tuned = [r for r in strong if not r["tuned_on"]], [r for r in strong if r["tuned_on"]]

# the example, step by step
s, r = S[EXAMPLE], next(r for r in R if (r["clip"], r["n"]) == EXAMPLE)
numbers = stretch(s, STORED[EXAMPLE])
last, found = last_tiles(s, numbers, r["one_request"])
rough = json.loads((shots.clips.OUT / "shots" / ("%s_%d.json" % EXAMPLE)).read_text())
rough_frames = shots.clips.prepare(s["clip"])["shots"][s["n"]]["frames"]
rough_tile = json.loads(rough["raw_chat"])["contact_tile"]
assert rough_frames[rough_tile - 1] == rough["chat_frame"] == r["coarse"]
at_contact = shots.film(s["clip"]).grab([r["one_request"]])[r["one_request"]].copy()
h, w = at_contact.shape[:2]
y0, x0, y1, x1 = r["kicker_box"]
cv2.rectangle(at_contact, (round(x0 * w / 1000), round(y0 * h / 1000)), (round(x1 * w / 1000), round(y1 * h / 1000)), (242, 194, 57), 5)
tile = last.index(r["one_request"]) + 1
model = {x["model_version"] for x in json.loads((EXACT / "kick3d-contact-exact.json").read_text())["steps"] if "model_version" in x}
example = dict(name=shots.clips.NAME[s["clip"]], shot=s["n"], fps=round(s["fps"], 2), start=s["a"], end=s["b"], reference=r["truth"], frame=r["one_request"], confidence=r["confidence"], box=r["kicker_box"],
               rough=dict(frame=r["coarse"], tile=rough_tile, tiles=len(rough_frames), confidence=rough["chat_confidence"], reply=rough["raw_chat"], picture=data_url((shots.clips.OUT / "sheets" / s["clip"] / ("coarse_%d.jpg" % s["n"])).read_bytes())),
               sent=dict(first=numbers[0], last=numbers[-1], count=len(numbers), back=designs.BACK, ahead=designs.AHEAD), box_picture=jpg(at_contact, 1280),
               search=dict(tiles=len(spread(len(numbers), N)), tile=[numbers[p] for p in spread(len(numbers), N)].index(found) + 1, frame=found, picture=data_url(sheet_path(s, "search_sheet").read_bytes())),
               last=dict(tiles=len(last), first=last[0], last=last[-1], tile=tile, picture=data_url(sheet_path(s, "last_sheet").read_bytes()), chosen=jpg(tiles(cv2.imread(str(sheet_path(s, "last_sheet"))))[tile - 1], quality=92)))

# the same kick from every picked shot of that clip
motion = [e for e in map(json.loads, MOTION.read_text().splitlines()) if e["step"] == "body3d_seq"][-1]
moved = {v["shot"]: dict(start=v["contact"], shift=v.get("shift"), used=v["used"]) for v in motion["views"]}
angles = []
for q in of[s["clip"]]:
    picture = None
    if q["one_request"] is not None:
        g = shots.film(s["clip"]).grab([q["one_request"]])[q["one_request"]]
        h, w = g.shape[:2]
        picture = jpg(P.cut(g, P.windows([q["kicker_box"]], [0], [0], w, h)[0]), 720)
    angles.append(dict(shot=q["n"], frame=q["one_request"], reference=q["truth"], confidence=q["confidence"], why=q["why"], picture=picture, fit=moved.get(q["n"])))

# the worst answers, by frames off, among the shots with a reliable reference frame
fails = []
for q in sorted(far, key=lambda r: -abs(r["one_request"] - r["truth"]))[:WORST]:
    k = (q["clip"], q["n"])
    sent = stretch(S[k], STORED[k])
    end, _ = last_tiles(S[k], sent, q["one_request"])
    g = shots.film(q["clip"]).grab([q["one_request"], q["truth"]])
    fails.append(dict(name=shots.clips.NAME[q["clip"]], shot=q["n"], frame=q["one_request"], reference=q["truth"], off=q["one_request"] - q["truth"], confidence=q["confidence"], rough=q["coarse"], seconds=round(abs(q["one_request"] - q["truth"]) / S[k]["fps"], 2),
                      sent=[sent[0], sent[-1]], in_sent=sent[0] <= q["truth"] <= sent[-1], last=[end[0], end[-1]], in_last=q["truth"] in end, chosen_picture=jpg(g[q["one_request"]], quality=80), reference_picture=jpg(g[q["truth"]], quality=80)))

data = dict(near=NEAR, sure=SURE, model=", ".join(sorted(model)), clips=clips_out, total=total, far=len(far), far_sure=sum(r["confidence"] >= SURE for r in far), fresh=dict(near=count(fresh)["near"], known=len(fresh)), tuned=dict(near=count(tuned)["near"], known=len(tuned)),
            example=example, angles=angles, motion=str(MOTION.relative_to(ROOT)), fails=fails,
            rows=[dict(name=shots.clips.NAME[r["clip"]], group="none" if r["truth"] is None else "weak" if r["weak"] else "strong", shot=r["n"], frame=r["one_request"], reference=r["truth"], off=None if None in (r["one_request"], r["truth"]) else r["one_request"] - r["truth"], confidence=r["confidence"], why=r["why"]) for r in R])
page = (HERE / "contact.template.html").read_text()
assert page.count("__DATA__") == 1
(HERE / "contact.html").write_text(page.replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
print("contact.html, %.1f MB" % ((HERE / "contact.html").stat().st_size / 1e6))
