"""The seven clips against last night's hosted runner and the laptop chain. Scoring only: run.py never reads any of this.
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/score.py run1 [run2 ...]        folders under out/; writes results.json, prints the tables"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAME = {"pulisic": "Pulisic", "ronaldo": "Ronaldo", "yamal": "Lamine Yamal", "seriea": "Serie A", "bellingham": "Bellingham", "vinicius": "Vinícius", "debruyne": "De Bruyne"}
FILM = {"pulisic": "pulisic-bicycle-kick.mp4", "ronaldo": "Nt8198a0acA/source.f616.mp4", "yamal": "7fq5-PfVlCg/source.f299.mp4", "seriea": "4ow3pfN9g88/source.mp4", "bellingham": "yfbTTmvIGG0/source.mp4",
        "vinicius": "PfofPAS4M2I/source.mp4", "debruyne": "RNVDMLhgVbk/source.f137.mp4"}


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def ball(verdict, ms, use):
    return "none (%s)" % verdict if ms is None else "%.1f (%s%s)" % (ms, verdict, "" if use else ", not to be shown")


def row(run, clip, old):
    d = HERE / "out" / run / clip
    if not (d / "timing.json").is_file():
        return dict(run=run, clip=clip, missing=True)
    ev, asked, took = lines(d / "events.jsonl"), lines(d / "requests.jsonl"), json.loads((d / "timing.json").read_text())
    last, contact = {e["step"]: e for e in ev}, {e["shot"]: e["frame"] for e in ev if e["step"] == "contact"}
    shots = last["cuts"]["shots"]
    known = [dict(shot=n, known=x["known"], given=contact.get(n)) for x in old["contacts"] for n, s in enumerate(shots) if s[0] <= x["known"] <= s[1]]
    cams = {e["shot"]: e["method"] for e in ev if e["step"] == "camera" and e["accepted"]}
    m, b, scene = last.get("body3d_seq") or {}, last.get("ball") or {}, (last.get("scene") or {}).get("scene")
    launch = b.get("launch") or {}
    names = {q["workflow"]: q["where"] for q in asked}
    return dict(run=run, clip=clip, shots=len(shots), picked=sum(e["picked"] for e in ev if e["step"] == "pick"), contacts_given=sum(f is not None for f in contact.values()), within_2=sum(x["given"] is not None and abs(x["given"] - x["known"]) <= 2 for x in known), known=len(known), contacts=known,
                cameras=cams, camera_why={e["shot"]: e["why"] for e in ev if e["step"] == "camera" and not e["accepted"]}, body=(last.get("body3d") or {}).get("verdict"), motion=m.get("verdict"), instants=len(m.get("times") or []) if m.get("joints") else 0, views_used=[v["shot"] for v in m.get("views", []) if v.get("used")],
                motion_why=[w[:250] for w in m.get("why") or []], toes=sum(q is not None for n in ("left_toe", "right_toe") for q in m.get(n) or []), toe_note=m.get("toe_note"), further=m.get("looked_further_out"), ball=b.get("verdict"), ball_ms=launch.get("speed_ms"), ball_use=launch.get("use"), ball_why=[w[:250] for w in b.get("why") or []],
                ball_from_ankle_m=(b.get("contact") or {}).get("from_ankle_m"), scene=None if scene is None else dict(players=len(scene["players"]), ball=len(scene["ball"]), **scene["quality"]["scene"]),
                seconds=took["seconds"], ready=took["ready"], steps=took["steps"], definitions=dict(Counter(names.values())), requests=dict(Counter(q["where"] for q in asked)), script_steps=sum("where" not in e for e in ev if e["step"] not in ("done", "body3d_seq_started") and not (e["step"] == "camera" and e["frame"] is None)),
                failed=[dict(workflow=q["workflow"], error=q["error"][:300]) for q in asked if q["error"]], error=last["done"].get("error"))


if __name__ == "__main__":
    runs, before = sys.argv[1:], {x["clip"]: x for x in json.loads((ROOT / "workflows_hosted/e2e/results.json").read_text())}
    rows = [row(r, c, before[c]) for c in NAME for r in runs]
    (HERE / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    print("| Clip | run | contacts within 2 frames | cameras accepted | motion | ball, m/s | seconds | definitions hosted / local / script |\n" + "|---" * 8 + "|")
    for c, name in NAME.items():
        o = before[c]
        n = "of %d" % o["known_contacts"] if o["known_contacts"] else ""
        good = lambda k: "%d %s%s" % (k, n, ", weak labels" if o["weak_labels"] else "") if n else "no labels"      # noqa: E731
        motion = lambda v, i, w: "refused" if v == "refused" else "%s, %d instants, %s views" % (v, i, w)      # noqa: E731
        print("| %s | laptop | %s | %d | %s | %s | - | - |" % (name, good(o["within_2_laptop"]), len(o["cameras_laptop"]), motion(o["motion_laptop"], o["instants_laptop"], "?"), ball(o["ball_laptop"], o["ball_ms_laptop"], o["ball_shown_laptop"])))
        print("| | last night | %s | %d (%d carried) | %s | %s | %.0f | - |" % (good(o["within_2"]), len(o["cameras"]), sum(m == "carried" for m in o["camera_methods"].values()), motion(o["motion"], o["instants"], len(o["views_used"])), ball(o["ball"], o["ball_ms"], o["ball_shown"]), o["seconds"]))
        for r in (r for r in rows if r["clip"] == c):
            if r.get("missing"):
                print("| | %s | not run |" % r["run"])
                continue
            print("| | %s | %s | %d (%d carried) | %s | %s | %.0f | %d / %d / %d |" % (r["run"], good(r["within_2"]), len(r["cameras"]), sum(m == "carried" for m in r["cameras"].values()), motion(r["motion"], r["instants"], len(r["views_used"])), ball(r["ball"], r["ball_ms"], r["ball_use"]), r["seconds"],
                  r["definitions"].get("workflow, hosted", 0), r["definitions"].get("workflow, local", 0), r["script_steps"]))
    print("\nSeconds per step, first start to last end (longest single call)")
    for r in rows:
        if not r.get("missing"):
            print("\n%s %s ready %.0f |" % (r["clip"], r["run"], r["ready"]), ", ".join("%s %.0f-%.0f (%.1f)" % (n, s["first_start"], s["last_end"], s["longest"]) for n, s in r["steps"].items()),
                  "\n  contacts", [(x["shot"], x["known"], x["given"]) for x in r["contacts"]], "| cams", r["cameras"], "last night", before[r["clip"]]["camera_methods"], "\n  motion", r["motion_why"][:2], "| ball", r["ball_why"][:3], r["ball_from_ankle_m"], "| toes", r["toes"], r["toe_note"], "| further", r["further"], "| scene", r["scene"], "\n  requests", r["requests"], "| failed", r["failed"], r["error"])
