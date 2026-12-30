"""Method A: contact frame from a vision model, coarse to fine.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    uv run python experiments/contact/contact_frame/method_a.py [--runs 3] [--cap 2.50] [--dry-run]

Coarse: 36 frames evenly spaced over the shot (full picture) -> the model picks a tile and boxes the kicker.
Fine: 25 consecutive frames around that tile, cropped around the box -> one frame. Only the key helper is used.
--version v2 (made after seeing v1 fail on small players and on boxes that missed the kicker): the same coarse and fine
frames and questions, but in bigger tiles spread over several pictures, and the box comes from a separate call on the one
chosen full frame. Resumable: an answer for the same prompt and pictures and run number is not asked again.
"""
import argparse
import hashlib
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
import cv2
import numpy as np

from common import FINE_HALF, HERE, ROOT, WORK, read_frames, shots, slug

sys.path.append(str(ROOT / "tools" / "keyhelper"))
import ask_openrouter  # noqa: E402
import client  # noqa: E402

MODEL = "google/gemini-4-argon"
BOX_PROMPT = """This is one frame of a football (soccer) video, around the moment a player performs an overhead (bicycle) kick.
Give a box around that player and the ball.
Reply with strict JSON only: {"box": [ymin, xmin, ymax, xmax] in 0..1000 of this picture, or null if you cannot tell which player}"""
SPLIT_NOTE = "\nThe tiles are spread over several pictures, in order; the numbers run on from one picture to the next."
COARSE_N = 36
TILE_W, TILE_H = 384, 216
CALL_ESTIMATE = 0.03

COARSE_PROMPT = """This is a contact sheet of %d frames evenly spaced through one shot of a football (soccer) video, in time order, tiles numbered 1..%d, left to right then top to bottom. In this shot a player performs an overhead (bicycle) kick.
Which tile is nearest the moment the kicker's boot strikes the ball?
Also give a box, inside that tile, around the kicker and the ball.
Reply with strict JSON only: {"contact_tile": 1..%d, "box": [ymin, xmin, ymax, xmax] in 0..1000 of that one tile, "confidence": number 0..1}"""

FINE_PROMPT = """This is a contact sheet of %d consecutive video frames, in time order, tiles numbered 1..%d, left to right then top to bottom, cropped around a player performing an overhead (bicycle) kick.
Which tile is the moment the kicker's boot strikes the ball? Look at where the ball is relative to the boot, and at where the ball's direction of travel changes: once the ball is moving away from the boot, contact was earlier.
Reply with strict JSON only: {"contact_tile": 1..%d, or null if the boot never meets the ball in these frames, "confidence": number 0..1}"""


def sheet(pictures, columns, path, size=(TILE_W, TILE_H), first=1):
    tiles = []
    for k, picture in enumerate(pictures):
        t = cv2.resize(picture, (size[0] - 4, size[1] - 4), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (44, 24), (0, 0, 0), -1)
        cv2.putText(t, str(k + first), (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


def sheets(pictures, per_sheet, columns, stem):
    """Several pictures of big tiles instead of one of small ones."""
    paths = []
    for i in range(0, len(pictures), per_sheet):
        paths.append(stem.parent / ("%s_%d.jpg" % (stem.name, len(paths) + 1)))
        sheet(pictures[i:i + per_sheet], columns, paths[-1], (640, 360), i + 1)
    return paths


class Ledger:
    def __init__(self, cap):
        self.cap, self.path, self.lock = cap, WORK / "cost.jsonl", threading.Lock()
        past = [json.loads(x) for x in self.path.read_text().splitlines()] if self.path.exists() else []
        self.spent, self.reserved = sum(x["cost"] for x in past), 0.0

    def ask(self, prompt, images, tag):
        with self.lock:
            if self.spent + self.reserved + CALL_ESTIMATE > self.cap:
                raise SystemExit("cost cap reached: spent $%.3f" % self.spent)
            self.reserved += CALL_ESTIMATE
        try:
            body = ask_openrouter.chat_body(MODEL, prompt, images, 8000)
            body["temperature"] = 0
            reply = ask_openrouter.call(body)
            cost = (reply.get("usage") or {}).get("cost")
            estimated = cost is None and bool(reply.get("choices"))
            cost = float(cost) if cost is not None else (CALL_ESTIMATE if estimated else 0.0)
            with self.lock:
                self.spent += cost
                entry = {"tag": tag, "cost": cost, **({"estimated": True} if estimated else {})}
                with self.path.open("a") as f:
                    f.write(json.dumps(entry) + "\n")
        finally:
            with self.lock:
                self.reserved -= CALL_ESTIMATE
        if not reply.get("choices"):
            raise ValueError(json.dumps(reply.get("error"))[:300])
        return reply["choices"][0]["message"].get("content"), cost


def answer(ledger, version, prompt, images, tag, run, check):
    mark = hashlib.sha1(prompt.encode() + b"".join(i.read_bytes() for i in images)).hexdigest()[:12]
    path = WORK / "answers" / ("%s_%s_%s_run%d.json" % (version, tag, mark, run))
    if path.exists():
        return json.loads(path.read_text())
    spent = 0.0
    for attempt in range(3):
        try:
            text, cost = ledger.ask(prompt, images, "%s_%s_run%d" % (version, tag, run))
            spent += cost
            data = check(json.loads(re.search(r"\{.*\}", text, re.S).group(0)))
            break
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            print("  %s run %d attempt %d: %s" % (tag, run, attempt + 1, str(error)[:200]), flush=True)
    else:
        return {"failed": True, "cost": spent}   # no usable answer (refused, unreadable); not cached, not "no contact"
    data["cost"] = spent
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def check_coarse(d):
    assert_tile(d["contact_tile"], COARSE_N)
    box = d.get("box")
    if not (isinstance(box, list) and len(box) == 4 and all(0 <= v <= 1000 for v in box)):
        raise ValueError("bad box")
    return {"contact_tile": d["contact_tile"], "box": box, "confidence": d.get("confidence")}


def check_box(d):
    box = d.get("box")
    if box is not None and not (isinstance(box, list) and len(box) == 4 and all(0 <= v <= 1000 for v in box)):
        raise ValueError("bad box")
    return {"box": box}


def check_fine(d, n):
    """n: tiles actually shown; the window is shorter than 2 * FINE_HALF + 1 at the ends of a shot."""
    if d["contact_tile"] is not None:
        assert_tile(d["contact_tile"], n)
    return {"contact_tile": d["contact_tile"], "confidence": d.get("confidence")}


def assert_tile(t, n):
    if type(t) is not int or not 1 <= t <= n:
        raise ValueError("bad tile %r" % (t,))


def crop_window(box, width, height):
    """16:9 window in source pixels around the box: at least 768 x 432, 1.6 x the box if that is larger."""
    y0, x0, y1, x1 = (box[0] / 1000 * height, box[1] / 1000 * width, box[2] / 1000 * height, box[3] / 1000 * width)
    w = int(round(min(width, max(768, 1.6 * (x1 - x0), 1.6 * (y1 - y0) * 16 / 9))))
    h = int(round(w * 9 / 16))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(round(min(max(cx - w / 2, 0), width - w)))
    top = int(round(min(max(cy - h / 2, 0), height - h)))
    return left, top, w, h


def run_shot(shot, version, runs, ledger, dry):
    a, b = shot["start"], shot["end"]
    coarse_frames = [a + int((b - a + 1) * (k + 0.5) / COARSE_N) for k in range(COARSE_N)]
    pictures = read_frames(shot["video"], set(coarse_frames))
    split = version == "v2"
    stem = WORK / "sheets" / (slug(shot["name"]) + "_coarse")
    coarse_prompt = COARSE_PROMPT % (COARSE_N, COARSE_N, COARSE_N)
    if split:
        coarse_paths = sheets([pictures[f] for f in coarse_frames], 12, 3, stem)
        coarse_prompt = coarse_prompt.replace("This is a contact sheet", "These are contact sheets") + SPLIT_NOTE
    else:
        coarse_paths = [stem.parent / (stem.name + ".jpg")]
        sheet([pictures[f] for f in coarse_frames], 6, coarse_paths[0])
    if dry:
        return None
    out = []
    for run in range(1, runs + 1):
        name = slug(shot["name"])
        coarse = answer(ledger, version, coarse_prompt, coarse_paths, name + "_coarse", run, check_coarse)
        if coarse.get("failed"):
            out.append({"run": run, "status": "failed", "failed_step": "coarse", "frame": None,
                        "cost": round(coarse["cost"], 5)})
            continue
        centre = coarse_frames[coarse["contact_tile"] - 1]
        frames = list(range(max(a, centre - FINE_HALF), min(b, centre + FINE_HALF) + 1))
        fine_pictures = read_frames(shot["video"], set(frames))
        h, w = fine_pictures[frames[0]].shape[:2]
        box, cost = coarse["box"], coarse["cost"]
        if split:
            full = WORK / "sheets" / ("%s_box_run%d.jpg" % (name, run))
            cv2.imwrite(str(full), fine_pictures[centre], [cv2.IMWRITE_JPEG_QUALITY, 90])
            boxed = answer(ledger, version, BOX_PROMPT, [full], name + "_box", run, check_box)
            box = boxed.get("box")   # a failed box call falls back to the full picture
            cost += boxed["cost"]
        left, top, cw, ch = crop_window(box, w, h) if box else (0, 0, w, h)
        crops = [fine_pictures[f][top:top + ch, left:left + cw] for f in frames]
        fine_stem = WORK / "sheets" / ("%s_%s_fine_run%d" % (version, name, run))
        fine_prompt = FINE_PROMPT % (len(frames), len(frames), len(frames))
        if split:
            fine_paths = sheets(crops, 9, 3, fine_stem)
            fine_prompt = fine_prompt.replace("This is a contact sheet", "These are contact sheets") + SPLIT_NOTE
        else:
            fine_paths = [fine_stem.parent / (fine_stem.name + ".jpg")]
            sheet(crops, 5, fine_paths[0])
        fine = answer(ledger, version, fine_prompt, fine_paths, name + "_fine", run,
                      lambda d: check_fine(d, len(frames)))
        tile = fine.get("contact_tile")
        cost += fine["cost"]
        status = "failed" if fine.get("failed") else "answered" if tile else "no contact"
        out.append({"run": run, "status": status, **({"failed_step": "fine"} if status == "failed" else {}),
                    "coarse_frame": centre, "crop": [left, top, cw, ch], "frame": frames[tile - 1] if tile else None,
                    "confidence": fine.get("confidence"), "cost": round(cost, 5)})
        print(shot["name"], version, "run", run, "coarse", centre, "->", out[-1]["frame"], "(hand %d)" % shot["hand"], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cap", type=float, default=2.5)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--version", choices=("v1", "v2"), default="v2")
    args = ap.parse_args()
    if not args.dry_run and not client.available("openrouter"):
        raise SystemExit("no key helper with the openrouter key")
    WORK.mkdir(exist_ok=True)
    ledger = Ledger(args.cap)
    todo = shots()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda s: run_shot(s, args.version, args.runs, ledger, args.dry_run), todo))
    if not args.dry_run:
        (WORK / ("method_a_%s.json" % args.version)).write_text(json.dumps(
            {"model": MODEL, "prompt_version": args.version, "temperature": 0,
             "prompts": {"coarse": COARSE_PROMPT, "fine": FINE_PROMPT, "box_v2": BOX_PROMPT, "split_note_v2": SPLIT_NOTE},
             "shots": {s["name"]: r for s, r in zip(todo, results)}}, indent=1))
        print("spent $%.4f" % ledger.spent)


if __name__ == "__main__":
    main()
