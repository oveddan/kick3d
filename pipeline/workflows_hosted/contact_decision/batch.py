"""All frames of a shot as one batch of pictures: the decision block answers each picture, a Python block in the same Workflow reduces the answers to one frame.
    batch.py build             # writes kick3d-contact-strips.json and kick3d-contact-touching.json
    batch.py cut               # cuts the pictures into out/batch/ (nothing is asked; the kicker's boxes come from contact_exact's stored answers)
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/contact_decision/batch.py ask [clip:n ...]
    batch.py table             # scores the stored answers and writes batch_results.json

Fixed before any score was seen: the questions, the pictures, the reduction rule (blocks: `reduce`), the window."""
import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent / "contact_exact")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402

KEEP = HERE / "out/batch"
STRIP, EVERY = 5, 2                # frames side by side; frames between two strips
MOST = 13e6                        # bytes of JPEG a request (contact_exact: 14 MB was taken, about 19 MB refused)
NAMES = {"strips": "kick3d-contact-strips", "touching": "kick3d-contact-touching"}
QUESTION = {"strips": "This is a strip of 5 consecutive video frames of a football (soccer) match, in time order from left to right, cropped around one player. Does this player's foot strike the ball within this strip, that is, does the foot first touch the ball in one of these 5 frames?",
            "touching": "This is one video frame of a football (soccer) match, cropped around one player. Is this player's foot touching the ball in this picture?"}
REDUCE = '''
def run_reduce(self, probabilities, numbers):
    """The run of neighbouring pictures round the highest answer, down to 0.9 of it; the frame is their weighted middle. No frame if the highest answer is under 0.5."""
    p = [None if v is None else float(v) for v in probabilities]
    kept = [round(v, 4) if v is not None else None for v in p]
    if len(p) != len(numbers) or all(v is None for v in p):
        return {"frame": None, "confidence": 0.0, "answers": kept, "why": "%d answers for %d pictures" % (sum(v is not None for v in p), len(numbers))}
    v = np.array([-1.0 if x is None else x for x in p])
    top = int(np.argmax(v))
    if v[top] < 0.5:
        return {"frame": None, "confidence": float(v[top]), "answers": kept, "why": "no picture got a yes"}
    a = b = top
    while a > 0 and v[a - 1] >= 0.9 * v[top]:
        a -= 1
    while b < len(v) - 1 and v[b + 1] >= 0.9 * v[top]:
        b += 1
    at = np.array(numbers[a:b + 1], dtype=float)
    return {"frame": int(round(float((at * v[a:b + 1]).sum() / v[a:b + 1].sum()))), "confidence": float(v[top]), "answers": kept, "why": None}
'''


def build():
    found = importlib.util.spec_from_file_location("hosted_build", HERE.parent / "build.py")
    b = importlib.util.module_from_spec(found)
    found.loader.exec_module(b)
    for way, name in NAMES.items():
        block = b.ours("OneFrame", "Many answers, one a picture, to one contact frame.", {"probabilities": {"is_dimensionality_reference": True}, "numbers": {}},
                       {"frame": "integer", "confidence": "float", "answers": "list_of_values", "why": "string"}, REDUCE, "run_reduce", output_dimensionality_offset=-1, accepts_empty_values=True)
        spec = b.workflow([{"type": "WorkflowImage", "name": "pictures"}, {"type": "WorkflowParameter", "name": "numbers"}], [block],
                          [b.step("rf/decision_model@v1", "ask", media="$inputs.pictures", model_version="gemini-decision-2", question_type="predicate", question=QUESTION[way], api_key="rf_key:account", max_concurrent_requests=16),
                           b.step("OneFrame", "reduce", probabilities="$steps.ask.probability", numbers="$inputs.numbers")],
                          {n: "$steps.reduce." + n for n in ("frame", "confidence", "answers", "why")})
        (HERE / (name + ".json")).write_text(json.dumps(spec, indent=1))


def stored_boxes(x, lo, hi):
    """designs.sheets asked for six boxes over the same stretch; its stored answer is read again. Nothing may be asked here."""
    import ask

    def no(*a, **k):
        raise RuntimeError("no stored boxes for this shot")
    ask.post = no
    return x.find(lo, hi)


def pictures(s):
    """-> {"strips": (numbers, [jpg]), "touching": ...}, or None when the stored answer has no kicker"""
    import designs
    import pictures as P
    x = designs.Shot(s)
    lo, hi = x.clip(s["coarse"] - designs.BACK * x.fps), x.clip(s["coarse"] + designs.AHEAD * x.fps)
    if not stored_boxes(x, lo, hi):
        return None
    frames = list(range(lo, hi + 1))
    crops = dict(zip(frames, x.crops(frames)))
    fit = lambda p, w, h: cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA if p.shape[1] > w else cv2.INTER_CUBIC)      # noqa: E731

    line = np.full((270, 4, 3), 255, np.uint8)      # tiles as on contact_exact's sheets; a square middle was dropped before scoring: it cut the kicker off on an unlabelled shot
    middles = list(range(lo + STRIP // 2, hi - STRIP // 2 + 1, EVERY))
    made = {"strips": (middles, [np.hstack([y for f in range(m - STRIP // 2, m + STRIP // 2 + 1) for y in (fit(crops[f], 480, 270), line)][:-1]) for m in middles]),
            "touching": (frames, [fit(crops[f], 960, 540) for f in frames])}
    out = {}
    for way, (numbers, ps) in made.items():
        for quality in (85, 75, 60, 45):
            data = [cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes() for p in ps]
            if sum(map(len, data)) <= MOST:
                break
        out[way] = (numbers, data)
    return out


def todo(only=()):
    import shots
    return [s for c in shots.clips.NAME for s in shots.shots(c) if ("%s:%d" % (c, s["n"]) in only if only else s["truth"] is not None)]


def path(way, s, end=".json"):
    return KEEP / ("%s_%s_%d%s" % (way, s["clip"], s["n"], end))


def cut(only=()):
    KEEP.mkdir(parents=True, exist_ok=True)
    for s in todo(only):
        made = pictures(s) if s["coarse"] is not None else None
        for way in NAMES:
            if made is None:
                path(way, s).write_text(json.dumps(dict(frame=None, why="no kicker in the stored boxes", requests=0, model_calls=0, seconds=0)))
                continue
            np.savez(path(way, s, ".npz"), numbers=made[way][0], data=np.array([np.frombuffer(d, np.uint8) for d in made[way][1]], dtype=object))
        print(s["clip"], s["n"], made and {w: (len(n), round(sum(map(len, d)) / 1e6, 1)) for w, (n, d) in made.items()}, flush=True)


def ask_one(way, s):
    import hosted
    if path(way, s).is_file():
        return json.loads(path(way, s).read_text())
    z = np.load(path(way, s, ".npz"), allow_pickle=True)
    numbers, data = [int(v) for v in z["numbers"]], [d.tobytes() for d in z["data"]]
    spec = json.loads((HERE / (NAMES[way] + ".json")).read_text())
    body = json.dumps(dict(specification=spec, inputs=dict(pictures=[hosted.image(d) for d in data], numbers=numbers))).encode()
    errors = []
    for k in range(3):
        t = time.time()
        status, _, answer = hosted.client.request("POST", hosted.URL, {"Content-Type": "application/json"}, body, 200)
        seconds = round(time.time() - t, 1)
        if status == 200:
            rows = json.loads(answer)["outputs"]
            out = dict(rows=len(rows), numbers=numbers, seconds=seconds, requests=k + 1, model_calls=len(data), megabytes=round(len(body) / 1e6, 1), errors=errors, **rows[0])
            path(way, s).write_text(json.dumps(out))
            return out
        errors.append("HTTP %d after %.0f s: %s" % (status, seconds, answer[:600].decode("utf8", "replace")))
        if status < 500 and status != 429 and b"webexec server" not in answer and b"Modal endpoint" not in answer:
            break
        time.sleep(3)
    return dict(failed=errors)


def ask(only=()):
    with ThreadPoolExecutor(3) as pool:
        jobs = [(w, s, pool.submit(ask_one, w, s)) for s in todo(only) for w in NAMES]
        for w, s, j in jobs:
            r = j.result()
            print(w, s["clip"], s["n"], r["failed"] if "failed" in r else (r["frame"], r["seconds"], r["model_calls"], r.get("rows"), sum(v is None for v in r.get("answers", [])), r.get("errors")), flush=True)


def table():
    """Scored as contact_exact/table.py: right = within 2 frames of the reference frame."""
    import shots
    exact = {(r["clip"], r["n"]): r for r in json.loads((HERE.parent / "contact_exact/results.json").read_text())}
    space = {"np": np}
    exec(REDUCE, space)
    R = []
    for s in todo():
        old = json.loads((shots.OUT / "exact" / ("%s_%d.json" % (s["clip"], s["n"]))).read_text())
        e = exact[s["clip"], s["n"]]
        row = dict(clip=s["clip"], n=s["n"], tuned_on=e["tuned_on"], weak=e["weak"], reference=s["truth"], rough=s["coarse"], sheets=dict(frame=e["one_request"], seconds=old["seconds"], model_calls=3))
        lo, hi = s["coarse"] - 0.75 * s["fps"], s["coarse"] + 0.05 * s["fps"]
        for w in NAMES:
            if not path(w, s).is_file():
                continue
            r = json.loads(path(w, s).read_text())
            row[w] = {k: r.get(k) for k in ("frame", "confidence", "why", "seconds", "requests", "model_calls", "megabytes", "errors", "answers", "numbers")}
            if r.get("answers"):         # the same stored answers, only those of the live chain's shorter stretch
                near = [(v, f) for v, f in zip(r["answers"], r["numbers"]) if lo <= f <= hi]
                row[w]["short_frame"] = space["run_reduce"](None, [v for v, _ in near], [f for _, f in near])["frame"] if near else None
                row[w]["simple_top"] = r["numbers"][int(np.argmax([-1 if v is None else v for v in r["answers"]]))]
        R.append(row)

    def cells(some, way, key="frame"):
        some = [r for r in some if way in r]
        return "%d/%d" % (sum(r[way].get(key) is not None and abs(r[way][key] - r["reference"]) <= 2 for r in some), len(some))
    ways = ("sheets", "strips", "touching")
    print("| | " + " | ".join(ways) + " | no frame given | median s | model calls |")
    for name, some in [(c, [r for r in R if r["clip"] == c]) for c in shots.clips.NAME] + [("reliable, all", [r for r in R if not r["weak"]]), ("reliable, tuned on", [r for r in R if not r["weak"] and r["tuned_on"]]), ("reliable, not tuned on", [r for r in R if not r["weak"] and not r["tuned_on"]]), ("weak", [r for r in R if r["weak"]])]:
        if some:
            print("| %s | %s | %s | %s | %s |" % (name, " | ".join(cells(some, w) for w in ways), ", ".join(str(sum(r[w]["frame"] is None for r in some if w in r)) for w in ways),
                  ", ".join("%.0f" % np.median([r[w]["seconds"] for r in some if w in r] or [0]) for w in ways), ", ".join("%.0f" % np.median([r[w]["model_calls"] for r in some if w in r] or [0]) for w in ways)))
    good = [r for r in R if not r["weak"]]
    print("reference frame inside the stretch asked about: %d/%d; inside the short one: %d/%d" % (sum(r["touching"]["numbers"][0] <= r["reference"] <= r["touching"]["numbers"][-1] for r in good if r.get("touching", {}).get("numbers")), len(good),
          sum(r["rough"] - 0.75 * f <= r["reference"] <= r["rough"] + 0.05 * f for r in good for f in [shots.clips.prepare(r["clip"])["fps"]]), len(good)))
    for w in ("strips", "touching"):
        off = sorted(abs(r[w]["frame"] - r["reference"]) for r in good if w in r and r[w]["frame"] is not None)
        print(w, "short stretch", cells(good, w, "short_frame"), "single highest picture", cells(good, w, "simple_top"), "middle and worst miss", np.median(off), off[-1], "requests", sum(r[w]["requests"] for r in R if w in r), "model calls", sum(r[w]["model_calls"] for r in R if w in r), "seconds max", max(r[w]["seconds"] for r in R if w in r), "errors", [x for r in R if w in r for x in r[w]["errors"] or []], "empty answers", sum(v is None for r in R if w in r for v in r[w]["answers"] or []))
        print("   ", [(r["clip"], r["n"], None if r[w]["frame"] is None else r[w]["frame"] - r["reference"], round(r[w]["confidence"] or 0, 2)) for r in R if w in r])
    (HERE / "batch_results.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in R) + "\n]\n")


if __name__ == "__main__":
    {"build": build, "table": table}.get(sys.argv[1], lambda: {"cut": cut, "ask": ask}[sys.argv[1]](sys.argv[2:]))()
