"""Seven clips against the stored laptop runs: results.json and the table.   pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/e2e/score.py FOLDER-UNDER-out
Scoring only: run.py never reads any of this."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "live/out"
NAME = {"yamal": "Lamine Yamal", "pulisic": "Pulisic", "ronaldo": "Ronaldo", "seriea": "Serie A", "bellingham": "Bellingham", "vinicius": "Vinícius", "debruyne": "De Bruyne"}
known = json.loads((ROOT / "workflows_hosted/contact_exact/results.json").read_text())
finder = {(x["clip"], x["kind"]): x["event"] for x in map(json.loads, (OUT / "ball-finder/results.jsonl").read_text().splitlines())}


def read(folder):
    ev = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    return ev, {e["step"]: e for e in ev}


def frames(ev, step="contact", key="frame"):
    return {e["shot"]: e.get(key) for e in ev if e["step"] == step}


def at(r):
    return {round(t, 3): np.array([[np.nan] * 3 if p is None else p for p in q], float) for t, q in zip(r["times"], r["joints"] or [])}


def apart(a, b):
    """cm between the 12 body joints at the instants both have: middle, 9 in 10; the same with left and right of each limb free; instants"""
    A, B = at(a), at(b)
    e, free = [], []
    for t in sorted(set(A) & set(B)):
        d = lambda k: np.linalg.norm(A[t][k] - B[t][5:], axis=1)      # noqa: E731
        own, other = d(np.arange(5, 17)), d(np.arange(5, 17).reshape(6, 2)[:, ::-1].ravel())
        e.append(own)
        free.append(own if np.nanmean(own) <= np.nanmean(other) else other)
    if not e or np.isnan(np.array(e)).all():
        return None
    return dict(middle=round(100 * float(np.nanmedian(e)), 1), nine_in_ten=round(100 * float(np.nanpercentile(e, 90)), 1), middle_sides_free=round(100 * float(np.nanmedian(free)), 1), instants=len(e))


def shifted(a, b, fps):
    """The middle distance if one motion is moved in time by up to 3 pictures: (cm, pictures). Says how much of `apart` is only another contact frame."""
    out = []
    for k in range(-3, 4):
        r = apart(dict(a, times=[round(round(t * fps + k) / fps, 4) for t in a["times"]]), b)
        out += [(r["middle"], k)] if r and r["instants"] >= 0.8 * min(len(a["times"]), len(b["times"])) else []
    return dict(zip(("middle", "pictures"), min(out))) if out else None


def speed(b):
    return ((b or {}).get("launch") or {}).get("speed_ms")


def clean(why):
    return [re.sub(r"/Users/\S+.*", "...", w)[:220] for w in why or []]


rows = []
for clip, name in NAME.items():
    folder = HERE / "out" / sys.argv[1] / clip
    ev, last = read(folder)
    lev, llast = read(OUT / ("cam-check-yamal" if clip == "yamal" else "cam-diagnosis/body-after/" + clip))
    took = json.loads((folder / "timing.json").read_text())
    given, before, shots = frames(ev), frames(lev), last["cuts"]["shots"]
    truth = [(x["n"], x["truth"], x["weak"]) for x in known if x["clip"] == clip and x["truth"] is not None]
    here = lambda f: next(n for n, s in enumerate(shots) if s[0] <= f <= s[1])      # noqa: E731
    checked = [dict(shot=here(f), known=f, given=given.get(here(f)), stored_laptop=before.get(n), weak_label=w) for n, f, w in truth]
    good = lambda k: sum(x[k] is not None and abs(x[k] - x["known"]) <= 2 for x in checked)      # noqa: E731
    seq, old, ball = last.get("body3d_seq") or {}, llast["body3d_seq"], last.get("ball")
    old_ball = llast.get("ball") or finder.get((clip, "sam3"))
    accepted = sorted(e["shot"] for e in ev if e["step"] == "camera" and e["accepted"])
    asked = [json.loads(x) for x in (folder / "requests.jsonl").read_text().splitlines()]
    row = dict(clip=clip, shots=len(shots), shots_same_as_laptop=[s[:2] for s in shots] == [s[:2] for s in llast["cuts"]["shots"]],
               picked=[e["shot"] for e in ev if e["step"] == "pick" and e["picked"]], picked_laptop=sorted(e["shot"] for e in lev if e["step"] == "pick" and e["picked"]),
               contacts_given=sum(f is not None for f in given.values()), known_contacts=len(checked), within_2=good("given"), within_2_laptop=good("stored_laptop"), weak_labels=any(x["weak_label"] for x in checked), contacts=checked, contact_frames=given, contact_frames_laptop=before,
               cameras=accepted, camera_methods={e["shot"]: e.get("method") for e in ev if e["step"] == "camera" and e["accepted"]}, cameras_laptop=sorted(e["shot"] for e in lev if e["step"] == "camera" and e["accepted"]),
               camera_why={e["shot"]: clean(e.get("why")) for e in ev if e["step"] == "camera" and not e["accepted"]},
               body=(last.get("body3d") or {}).get("verdict"), motion=seq.get("verdict"), motion_why=clean(seq.get("why")), instants=len(seq.get("times") or []), views_used=[v["shot"] for v in seq.get("views", []) if v.get("used")],
               kicking_foot=seq.get("kicking_foot"), kicking_foot_laptop=old.get("kicking_foot"), motion_laptop=old["verdict"], instants_laptop=len(old["times"]), apart_cm=apart(seq, old) if seq.get("joints") and old.get("joints") else None,
               apart_if_moved_in_time=shifted(seq, old, last["cuts"]["fps"]) if seq.get("joints") and old.get("joints") else None,
               ball=(ball or {}).get("verdict"), ball_why=clean((ball or {}).get("why")), ball_ms=speed(ball), ball_shown=((ball or {}).get("launch") or {}).get("use"), ball_laptop=(old_ball or {}).get("verdict"), ball_ms_laptop=speed(old_ball), ball_shown_laptop=((old_ball or {}).get("launch") or {}).get("use"),
               seconds=took["seconds"], requests_sent=len(asked), steps=took["steps"], requests=dict(Counter(x["workflow"] for x in asked)), failed_requests=[x for x in asked if x["error"]], error=last["done"].get("error"))
    rows.append(row)
(HERE / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
print("| Clip | shots / picked | contacts given | within 2 frames of known (laptop) | cameras (laptop) | motion | apart from laptop, cm: middle (best within 3 frames) | ball m/s, hosted / laptop | seconds |\n" + "|---" * 9 + "|")
show = lambda v, ms, use: "%s%s" % ("none" if ms is None else "%.1f" % ms, "" if ms is None else " (%s%s)" % (v, "" if use else ", not to be shown"))      # noqa: E731
for r in rows:
    a = r["apart_cm"]
    print("| %s | %d / %d | %d | %s | %d (%d) | %s | %s | %s / %s | %.0f |" % (NAME[r["clip"]], r["shots"], len(r["picked"]), r["contacts_given"], "%d of %d (%d)%s" % (r["within_2"], r["known_contacts"], r["within_2_laptop"], ", weak labels" if r["weak_labels"] else "") if r["known_contacts"] else "no labels",
          len(r["cameras"]), len(r["cameras_laptop"]), "%s, %d instants, %d views" % (r["motion"], r["instants"], len(r["views_used"])) if r["motion"] != "refused" else "refused", "%.1f (%.1f)" % (a["middle"], r["apart_if_moved_in_time"]["middle"]) if a else "-",
          show(r["ball"], r["ball_ms"], r["ball_shown"]), show(r["ball_laptop"], r["ball_ms_laptop"], r["ball_shown_laptop"]), r["seconds"]))
for r in rows:
    print("\n", r["clip"], "| shots same", r["shots_same_as_laptop"], "| picks", r["picked"], r["picked_laptop"], "| cams", r["camera_methods"], r["cameras_laptop"], "| feet", r["kicking_foot"], r["kicking_foot_laptop"], "| requests", r["requests_sent"], "| error", r["error"], [(x["workflow"], x["error"][:160]) for x in r["failed_requests"]],
          "\n  contacts", [(x["shot"], x["known"], x["given"], x["stored_laptop"]) for x in r["contacts"]], "\n  motion", r["motion_why"][:4], "\n  ball", r["ball_why"], "\n  apart", r["apart_cm"], "laptop instants", r["instants_laptop"], "\n  refused cams", {k: v[:3] for k, v in r["camera_why"].items()})
