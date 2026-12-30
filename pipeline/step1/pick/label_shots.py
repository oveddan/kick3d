"""Ask vision models (OpenRouter) what each shot is. One process, one key read (one 1Password prompt) for all videos and models.

    /usr/bin/python3 pipeline/step1/pick/label_shots.py [VIDEO_ID ...] [--model ID ...] [--cap 1.00] [--dry-run]
    pipeline/workflow/.venv/bin/python pipeline/step1/pick/label_shots.py --refine-contact ...   (needs cv2 to cut the extra frames)
Run contact_sheets.py first. Per model and video:
  1. one call per shot, each on its own: what this shot shows (no idea of a "main action" is passed in);
  2. one consolidation call: all those descriptions plus sheets/<id>/video.jpg -> same-action clusters, a verdict per shot;
  3. with --refine-contact only: one call per main-action shot with 8 frames around the chosen contact tile.
Writes out/<id>/labels_v2/, consolidation/, refine/. Resumable: an answer for the same input is not asked again. The cap
counts all spend ever logged in out/cost.log. It is approximate: before a call it sets aside an estimate (or the dearest
such call so far), so a call that costs more than that can pass the cap. The key is read by the openrouter skill's own ask.py functions, held in
memory only, never logged.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True  # never write into the skill folder

from common import OUT, SHEETS, VIDEOS, is_main, video_id_of, video_path, write_json  # noqa: E402

ASK = Path.home() / ".claude/skills/openrouter/scripts/ask.py"
DEFAULT_MODEL = "google/gemini-4-argon"
# rough dollars per call. argon per shot: measured $0.0075-0.019 (mean $0.009) on 28 shot calls; consolidation not yet measured
EST_PER_CALL = {"google/gemini-4-argon": {"shot": 0.012, "consolidate": 0.05, "refine": 0.012}}
EST_OTHER = {"shot": 0.05, "consolidate": 0.15, "refine": 0.05}
MAX_TOKENS = {"shot": 6000, "consolidate": 16000, "refine": 6000}
WORKERS = 4

SHOT_KINDS = ("live_play", "replay", "celebration", "crowd_bench", "graphic", "other")
KINDS = ("live", "replay_main_action", "other_action", "celebration", "crowd_bench", "graphic", "other")
ENUMS = {"kind": SHOT_KINDS, "framing": ("wide", "medium", "tight"), "pitch_lines_visible": ("none", "few", "many")}

# The per-shot prompt is the same for every shot of every video on purpose: nothing learned elsewhere may steer it.
SHOT_PROMPT = """This is a contact sheet of ONE shot from a football (soccer) highlight video: 6 frames evenly spaced in time, tiles numbered 1..6, left to right then top to bottom.
Describe only what this shot shows. You know nothing about the rest of the video; do not guess about it.

Reply with strict JSON only, no other text, with exactly these keys:
{"description": "factual, at most 40 words: who (kit colour, shirt number if readable) does what (type of kick or header, e.g. overhead kick, volley), where on the pitch, what happens to the ball",
 "kind": "live_play" | "replay" | "celebration" | "crowd_bench" | "graphic" | "other",
 "kick_visible": true if a shot on goal, or a kick or header at the ball, happens in this shot, else false,
 "framing": "wide" | "medium" | "tight",
 "pitch_lines_visible": "none" | "few" | "many",
 "main_player_visible_fraction": number 0..1, the share of the 6 tiles showing the player this shot is mostly about (0 if nobody in particular),
 "contact_tile": the tile 1..6 nearest the moment the foot or head strikes the ball for the most important kick in this shot, or null if there is none,
 "slow_motion": true if it looks like slow motion (a guess), else false,
 "confidence": number 0..1 in the description}
Say a goal was scored only if the frames show it."""

CONSOLIDATE_PROMPT = """You are looking at a whole football (soccer) highlight video, shot by shot.
The attached image has 3 frames of every shot, in time order, each marked S<shot number>. Below is a description of each shot, written by a viewer who saw ONLY that shot (6 frames of it) and knew nothing about the rest. The descriptions can be wrong, especially about where the ball went.

How highlight videos are usually cut: there is ONE main action (usually a goal or a spectacular kick), shown live once and then replayed several times from different angles, mixed with celebration and crowd shots. A replay may look very different from the live picture: filmed from the other side (so left and right are swapped), from behind or inside the goal, much closer, or in slow motion. Do not reject a replay because the ball seems to go another way or to end differently from one viewpoint. Match shots by kit colours, shirt numbers, the movement of the body (the same unusual kick), and the positions of the players. There may also be other attacks that are not the main action.

Shots:
%s

Do three things: group the shots that show the SAME action; pick the main action (the one replayed most, or the goal); judge every shot.
Reply with strict JSON only, no other text:
{"clusters": [{"id": 1, "shots": [shot numbers], "action": "at most 25 words"}],
 "main_cluster": id of the main action's cluster,
 "shots": [{"shot": shot number, "kind": "live" | "replay_main_action" | "other_action" | "celebration" | "crowd_bench" | "graphic" | "other",
            "shows_main_action": true if the main action itself (the build-up or the strike, not only its aftermath) is in the shot,
            "confidence": number 0..1, "reason": "at most 20 words"}]}
List every shot number exactly once in "shots". Clusters are only for shots showing play; leave crowd, celebration and graphic shots out of them. "live" is the original real-time broadcast of the main action, even if the same shot goes on into the celebration. When unsure whether a shot shows the main action, give a low confidence."""

REFINE_PROMPT = """This is a contact sheet of 8 frames from one short stretch of a football (soccer) shot, in time order, tiles numbered 1..8, left to right then top to bottom.
In this stretch: %s
Which tile is nearest the moment the foot (or head) strikes the ball?
Reply with strict JSON only: {"contact_tile": 1..8, or null if no tile is near a contact, "confidence": number 0..1}"""


def estimate_for(model, stage):
    return EST_PER_CALL.get(model, EST_OTHER)[stage]


def stage_of(tag):
    last = tag.rsplit("/", 1)[-1]
    return "shot" if last.startswith("shot_") else "refine" if last.startswith("refine_") else "consolidate"


def load_ask():
    spec = importlib.util.spec_from_file_location("openrouter_ask", str(ASK))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Stop(Exception):
    pass


def load_helper():
    """tools/keyhelper/client.py when KICK3D_KEYHELPER is set and a helper answers, else False (then the key is read as before)."""
    if not os.environ.get("KICK3D_KEYHELPER"):
        return False
    sys.path.append(str(Path(__file__).resolve().parents[3] / "tools" / "keyhelper"))
    import client
    return client if client.available("openrouter") else False


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # never carry the key to another address
        return None


class Client:
    def __init__(self, cap, ledger):
        self.ask, self.cap, self.ledger = None, cap, ledger
        self.key, self.key_error = None, None
        self.helper = None  # not looked for until the first call: a dry run contacts nothing
        self.lock = threading.Lock()
        self.reserved = 0.0
        past = [json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
        self.spent = sum(x["cost"] for x in past)
        self.dearest = {}  # per (model, stage), the most one call has cost: what to set aside for each call in flight
        for x in past:
            seen = (x["model"], stage_of(x["tag"]))
            self.dearest[seen] = max(x["cost"], self.dearest.get(seen, 0.0))
        self.stopped = None
        self.calls = 0

    def scrub(self, text):
        return str(text).replace(self.key, "[key]") if self.key else str(text)

    def get_key(self):
        with self.lock:
            if self.helper is None:
                self.helper = load_helper()
            if self.helper:  # the key stays in the helper
                return ""
            if self.key_error:  # one prompt only: a refused prompt is not asked again
                raise Stop(self.key_error)
            if self.key is None:
                try:
                    self.key = self.ask.read_key()
                except (SystemExit, OSError) as error:
                    self.key_error = "no key: %s" % error
                    raise Stop(self.key_error)
                if not self.key:
                    self.key_error = "no key: empty answer"
                    raise Stop(self.key_error)
            return self.key

    def post(self, body):
        """(reply dict, fatal). Error text is scrubbed BEFORE it is shortened."""
        if self.helper:
            try:
                status, headers, raw = self.helper.request("POST", self.ask.API + "chat/completions", {"Content-Type": "application/json"},
                                                     json.dumps(body).encode(), timeout=600)
                if 200 <= status < 300:
                    return dict(json.loads(raw)), False
                return ({"error": "HTTP %d: %s" % (status, raw.decode(errors="replace")[:300])},
                        status in (301, 302, 307, 308, 400, 401, 402, 403, 404) or "x-keyhelper-error" in headers)
            except Exception as error:  # "refused" means the helper sent nothing
                return {"error": str(error)[:300]}, bool(getattr(error, "refused", False))
        request = urllib.request.Request(self.ask.API + "chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
        try:
            with urllib.request.build_opener(NoRedirect).open(request, timeout=600) as response:
                return dict(json.load(response)), False
        except urllib.error.HTTPError as error:
            text = self.scrub(error.read().decode(errors="replace"))[:300]
            return {"error": "HTTP %d: %s" % (error.code, text)}, error.code in (301, 302, 307, 308, 400, 401, 402, 403, 404)
        except Exception as error:  # timeouts, resets, bad JSON
            return {"error": self.scrub(error)[:300]}, False

    def chat(self, model, prompt, image, tag):
        """Reply text of one call, under the cap."""
        self.get_key()
        stage = stage_of(tag)
        with self.lock:
            estimate = max(estimate_for(model, stage), self.dearest.get((model, stage), 0.0))
            if self.stopped:
                raise Stop(self.stopped)
            if self.spent + self.reserved + estimate > self.cap + 1e-9:
                self.stopped = "cost cap $%.2f reached (spent $%.4f)" % (self.cap, self.spent)
                raise Stop(self.stopped)
            self.reserved += estimate
            self.calls += 1
        cost, fatal, reply = estimate, False, {}
        try:
            body = self.ask.chat_body(model, prompt, [image])
            body.update(temperature=0, max_tokens=MAX_TOKENS[stage])
            reply, fatal = self.post(body)
            used = (reply.get("usage") or {}).get("cost")
            if used is not None:
                cost = float(used)
            elif fatal:
                cost = 0.0  # refused before any work; other failures are counted at the estimate
        finally:
            with self.lock:
                self.reserved -= estimate
                self.spent += cost
                self.dearest[(model, stage)] = max(cost, self.dearest.get((model, stage), 0.0))
                self.ledger.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger.open("a") as f:
                    f.write(json.dumps({"tag": tag, "model": model, "cost": cost, "t": int(time.time())}) + "\n")
        if not reply.get("choices"):
            message = self.scrub(reply.get("error", reply))[:300]
            if fatal:
                with self.lock:
                    self.stopped = message
                raise Stop(message)
            raise ValueError(message)
        return self.scrub(reply["choices"][0]["message"].get("content"))


def parse_json(text):
    found = re.search(r"\{.*\}", text, re.S)
    if not found:
        raise ValueError("no JSON in reply")
    return json.loads(found.group(0))


def is_share(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def line(value, limit=300):
    return " ".join(str(value).split())[:limit]


def check_label(data):
    for key, allowed in ENUMS.items():
        if data.get(key) not in allowed:
            raise ValueError("bad " + key)
    for key in ("kick_visible", "slow_motion"):
        if not isinstance(data.get(key), bool):
            raise ValueError("bad " + key)
    for key in ("main_player_visible_fraction", "confidence"):
        if not is_share(data.get(key)):
            raise ValueError("bad " + key)
    contact = data.get("contact_tile")
    if contact is not None and (type(contact) is not int or not 1 <= contact <= 6):
        raise ValueError("bad contact_tile")
    if not isinstance(data.get("description"), str) or not data["description"].strip():
        raise ValueError("no description")
    keys = ("kind", "kick_visible", "framing", "pitch_lines_visible", "main_player_visible_fraction", "contact_tile",
            "slow_motion", "confidence")
    return dict({k: data.get(k) for k in keys}, description=line(data["description"]))


def check_consolidation(numbers):
    def check(data):
        shots = {}
        for item in data["shots"]:
            n = item.get("shot")
            if type(n) is not int or n not in numbers or str(n) in shots:
                raise ValueError("bad or repeated shot number %r" % (n,))
            if item.get("kind") not in KINDS or not isinstance(item.get("shows_main_action"), bool) or not is_share(item.get("confidence")):
                raise ValueError("bad verdict for shot %d" % n)
            shots[str(n)] = {"kind": item["kind"], "shows_main_action": item["shows_main_action"],
                             "confidence": item["confidence"], "reason": line(item.get("reason", ""))}
        if len(shots) != len(numbers):
            raise ValueError("%d shots judged, %d expected" % (len(shots), len(numbers)))
        clusters, ids, grouped = [], set(), set()
        for c in data["clusters"]:
            if type(c.get("id")) is not int or any(type(n) is not int or n not in numbers for n in c["shots"]):
                raise ValueError("bad cluster")
            if c["id"] in ids:
                raise ValueError("repeated cluster id %d" % c["id"])
            if len(set(c["shots"])) != len(c["shots"]) or grouped & set(c["shots"]):
                raise ValueError("a shot is in more than one cluster, or twice in one")
            ids.add(c["id"])
            grouped.update(c["shots"])
            clusters.append({"id": c["id"], "shots": c["shots"], "action": line(c.get("action", ""))})
        main = data.get("main_cluster")
        found = [c for c in clusters if c["id"] == main]
        if not found:
            raise ValueError("main_cluster is not one of the clusters")
        return {"clusters": clusters, "main_cluster": main, "main_action": found[0]["action"],
                "main_shots": found[0]["shots"], "shots": shots}
    return check


def check_refine(data):
    tile = data.get("contact_tile")
    if tile is not None and (type(tile) is not int or not 1 <= tile <= 8):
        raise ValueError("bad contact_tile")
    if not is_share(data.get("confidence")):
        raise ValueError("bad confidence")
    return {"contact_tile": tile, "confidence": data["confidence"]}


def asked(client, model, prompt, image, tag, check, attempts=2):
    for attempt in range(attempts):
        try:
            return check(parse_json(client.chat(model, prompt, image, tag)))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            print("  %s attempt %d failed: %s" % (tag, attempt + 1, client.scrub(error)[:200]))
    return None


def sha(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def mark(prompt, image):
    """What an answer was given to: the same prompt and picture need not be asked again."""
    return hashlib.sha1((prompt + "\0" + sha(image)).encode()).hexdigest()[:12]


def span(shot):
    return "%d-%d" % (shot["start"], shot["end"])


def load(path, empty):
    return json.loads(path.read_text()) if path.is_file() else empty


def shot_lines(shots, labels, fps):
    out = []
    for s in shots:
        x = labels.get(span(s))
        head = "S%d | %.1fs long, starts at %.0fs" % (s["n"], s["seconds"], s["start"] / fps)
        if not x:
            out.append(head + " | (no description)")
            continue
        out.append('%s | %s, %s framing%s | kick visible: %s | "%s"' % (
            head, x["kind"], x["framing"], ", slow motion" if x["slow_motion"] else "",
            "yes" if x["kick_visible"] else "no", x["description"]))
    return "\n".join(out)


def main_numbers(verdict):
    """Shots judged to show the main action."""
    if not verdict:
        return set()
    return {int(n) for n, v in verdict["shots"].items() if is_main(int(n), v, verdict["main_shots"])}


def plan(video_id, model, out_dir, sheets_dir, refine):
    """What is left to ask for one video and model."""
    data = json.loads((out_dir / video_id / "shots.json").read_text())
    shots, sheets = data["shots"], sheets_dir / video_id
    missing = [p for p in [sheets / "video.jpg"] + [sheets / ("shot_%d.jpg" % s["n"]) for s in shots] if not p.is_file()]
    if missing:
        raise SystemExit("missing %s: run contact_sheets.py %s first (--video-sheet-only if only video.jpg)" % (missing[0], video_id))
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", model) + ".json"
    job = {"video": video_id, "model": model, "shots": shots, "sheets": sheets, "fps": data.get("fps") or 25.0,
           "path": data.get("video"), "refine": refine, "out": out_dir / video_id}
    for kind, folder, empty in (("labels", "labels_v2", {"model": model, "shots": {}}),
                                ("verdict", "consolidation", {}), ("refined", "refine", {"model": model, "shots": {}})):
        job[kind + "_path"] = out_dir / video_id / folder / name
        job[kind] = load(job[kind + "_path"], empty)
    job["todo"] = []
    for s in shots:
        image = sheets / ("shot_%d.jpg" % s["n"])
        done = job["labels"]["shots"].get(span(s))
        if not (done and done.get("input") == mark(SHOT_PROMPT, image)):
            job["todo"].append((s, image))
    job["prompt"] = CONSOLIDATE_PROMPT % shot_lines(shots, job["labels"]["shots"], job["fps"])
    job["consolidate"] = bool(job["todo"]) or job["verdict"].get("input") != mark(job["prompt"], sheets / "video.jpg")
    return job


def to_refine(job):
    """[(shot, label)] of main-action shots with a contact tile and no refined answer for it yet."""
    wanted = main_numbers(job["verdict"] or None)
    out = []
    for s in job["shots"]:
        x = job["labels"]["shots"].get(span(s))
        if s["n"] in wanted and x and x["contact_tile"]:
            done = job["refined"]["shots"].get(span(s))
            if not (done and done.get("from") == x["input"] + str(x["contact_tile"])):
                out.append((s, x))
    return out


def refine_sheet(job, shot, contact_tile):
    """(picture, frame numbers). cv2 is only needed here."""
    from contact_sheets import refine_sheet as write, refine_window
    frames = refine_window(shot, contact_tile)
    path = job["sheets"] / ("refine_%d_%d-%d.jpg" % (shot["n"], frames[0], frames[-1]))
    write(job["path"] or video_path(job["video"]), frames, path)
    return path, frames


def pooled(function, items):
    """How many of the items failed."""
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return sum(not ok for ok in pool.map(function, items))


def run_job(client, job):
    """Number of answers still missing."""
    video, model, labels = job["video"], job["model"], job["labels"]
    lock = threading.Lock()

    def one(item):
        shot, image = item
        try:
            label = asked(client, model, SHOT_PROMPT, image, "%s/%s/shot_%d" % (video, model, shot["n"]), check_label)
        except Stop:
            return False
        if not label:
            return False
        with lock:
            labels["shots"][span(shot)] = dict(label, shot=shot["n"], input=mark(SHOT_PROMPT, image), sheet=sha(image))
            write_json(job["labels_path"], labels)
        print("  %s shot %d: %s kick=%s - %s" % (video, shot["n"], label["kind"], label["kick_visible"], label["description"]))
        return True

    # the first call goes alone: a refused key or a surprising price is learned before others are in flight
    left = sum(not one(item) for item in job["todo"][:1]) + pooled(one, job["todo"][1:])
    if client.stopped:
        return left + 1
    # consolidation: after every per-shot answer that could be had
    image = job["sheets"] / "video.jpg"
    prompt = CONSOLIDATE_PROMPT % shot_lines(job["shots"], labels["shots"], job["fps"])
    if job["verdict"].get("input") != mark(prompt, image):
        answer = asked(client, model, prompt, image, "%s/%s/consolidate" % (video, model),
                       check_consolidation({s["n"] for s in job["shots"]}))
        if not answer:
            return left + 1
        job["verdict"] = dict(answer, model=model, input=mark(prompt, image),
                              ranges={str(s["n"]): span(s) for s in job["shots"]})
        write_json(job["verdict_path"], job["verdict"])
    print("%s %s main action: %s (shots %s)" % (video, model, job["verdict"]["main_action"], job["verdict"]["main_shots"]))
    if not job["refine"]:
        return left

    def closer(item):
        shot, label = item
        try:
            picture, frames = refine_sheet(job, shot, label["contact_tile"])
            answer = asked(client, model, REFINE_PROMPT % label["description"], picture,
                           "%s/%s/refine_%d" % (video, model, shot["n"]), check_refine)
        except Stop:
            return False
        except Exception as error:  # a video that cannot be read must not lose the other answers
            print("  %s shot %d refine failed: %s" % (video, shot["n"], client.scrub(error)[:200]))
            return False
        if not answer:
            return False
        tile = answer["contact_tile"]
        with lock:
            job["refined"]["shots"][span(shot)] = dict(answer, shot=shot["n"], frames=frames,
                                                       contact_frame=frames[tile - 1] if tile else None,
                                                       **{"from": label["input"] + str(label["contact_tile"])})
            write_json(job["refined_path"], job["refined"])
        return True

    return left + pooled(closer, to_refine(job))


def count(job):
    """(calls, dollars, refine calls, refine dollars). The refine figures are an upper bound until the verdict is in."""
    calls = len(job["todo"]) + job["consolidate"]
    cost = len(job["todo"]) * estimate_for(job["model"], "shot") + job["consolidate"] * estimate_for(job["model"], "consolidate")
    if job["consolidate"]:
        more = len(job["shots"])
    else:
        more = len(to_refine(job))
    return calls, cost, more, more * estimate_for(job["model"], "refine")


def write_prompts(job):
    folder = job["out"] / "prompts_v2"
    folder.mkdir(parents=True, exist_ok=True)
    for s in job["shots"]:
        (folder / ("shot_%d.md" % s["n"])).write_text(SHOT_PROMPT + "\n")
    (folder / "consolidate.md").write_text(job["prompt"] + "\n")
    (folder / "refine.md").write_text(REFINE_PROMPT % "<the shot's own description>" + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", help="default: " + " ".join(VIDEOS))
    ap.add_argument("--model", action="append", help="repeatable; default " + DEFAULT_MODEL)
    ap.add_argument("--cap", type=float, default=1.00, help="approximate limit in dollars, over everything in out/cost.log (default 1.00)")
    ap.add_argument("--refine-contact", action="store_true", help="one more call per main-action shot for the contact frame")
    ap.add_argument("--dry-run", action="store_true", help="write prompts, count calls and estimate cost; no key, no network")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--sheets-dir", type=Path, default=SHEETS)
    args = ap.parse_args(argv)
    if args.refine_contact and not args.dry_run and importlib.util.find_spec("cv2") is None:
        raise SystemExit("--refine-contact needs cv2: run with pipeline/workflow/.venv/bin/python")
    models = list(dict.fromkeys(args.model or [DEFAULT_MODEL]))
    videos = [video_id_of(v) for v in args.videos] or list(VIDEOS)
    jobs = [plan(v, m, args.out_dir, args.sheets_dir, args.refine_contact) for v in videos for m in models]
    client = Client(args.cap, args.out_dir / "cost.log")
    total_calls, total_cost, extra_calls, extra_cost = 0, 0.0, 0, 0.0
    for job in jobs:
        calls, cost, more, more_cost = count(job)
        total_calls, total_cost = total_calls + calls, total_cost + cost
        extra_calls, extra_cost = extra_calls + more, extra_cost + more_cost
        print("%s %s: %d shots, %d to ask, %d calls, about $%.2f (refine: up to %d more, about $%.2f)" % (
            job["video"], job["model"], len(job["shots"]), len(job["todo"]), calls, cost, more, more_cost))
    if args.refine_contact:
        total_calls, total_cost = total_calls + extra_calls, total_cost + extra_cost
    print("total%s: %d calls, about $%.2f; already spent $%.4f; cap $%.2f%s" % (
        " with refine at its upper bound" if args.refine_contact else "", total_calls, total_cost, client.spent, args.cap,
        "  (WOULD STOP AT THE CAP)" if client.spent + total_cost > args.cap else ""))
    if not args.refine_contact:
        print("--refine-contact would add up to %d calls, about $%.2f" % (extra_calls, extra_cost))
    if args.dry_run:
        for job in jobs:
            write_prompts(job)
        print("dry run: prompts written, nothing sent, no key read")
        return 0
    if not total_calls and not (args.refine_contact and any(to_refine(job) for job in jobs)):
        print("nothing to ask")
        return 0
    client.ask = load_ask()
    left = 0
    for job in jobs:
        if client.stopped:
            left += len(job["todo"]) + job["consolidate"]
            continue
        try:
            left += run_job(client, job)
        except Stop as error:
            client.stopped = client.stopped or client.scrub(error)
            left += 1
    if client.stopped:
        print("stopped: %s" % client.stopped)
    print("calls made: %d; spent in total $%.4f; answers still missing: %d" % (client.calls, client.spent, left))
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
