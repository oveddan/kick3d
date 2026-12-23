"""Serves the marking page and saves the marks. Standard library only.

    python3 handmarks/server.py            then open http://127.0.0.1:8773

Every change is written to marks/<picture>.json at once (to a temporary file, then renamed) and added to that file's
history, which only grows. The rules that keep the feet blind live here, not in the page: see Store.
"""
import sys
sys.path[:] = [p for p in sys.path if not p.rstrip("/").endswith("handmarks")]   # select.py here would hide Python's own "select"
import argparse, hashlib, json, math, os, threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 8773
FEET = ["right_ankle", "right_toe", "left_ankle", "left_toe"]                       # stage 1, in the order asked
OTHERS = ["head"] + [f"{s}_{j}" for j in ("shoulder", "elbow", "wrist", "hip", "knee") for s in ("right", "left")]   # stage 2
STATUSES = ("placed", "hidden", "cant_tell")


class Refused(Exception):
    def __init__(self, text, code=409): super().__init__(text); self.code = code


def now(): return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def number(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi: raise Refused(f"{name} is missing or out of range", 400)
    return v


class Store:
    """The marks of every picture. Stage "blind": only the feet can be changed and no proposal is given out. Lock ->
    stage "check": only the other joints can be changed. Reopen -> stage "reopened": feet again, every change flagged."""

    def __init__(self, frames, proposals, folder):
        self.frames = {f["id"]: f for f in frames["frames"]}; self.order = [f["id"] for f in frames["frames"]]; self.sha = frames["sha256"]
        got = hashlib.sha256(json.dumps(frames["frames"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if got != self.sha: raise SystemExit("frames.json was edited: its list does not match its hash")
        self.prop = proposals["pictures"]; self.body = proposals["source_sha256"]; self.dir = Path(folder); self.dir.mkdir(exist_ok=True); self.guard = threading.RLock()
        if any(set(p) != set(OTHERS) for p in self.prop.values()): raise SystemExit("proposals.json does not hold exactly the stage-2 joints")

    def path(self, pid):
        if pid not in self.frames: raise Refused("no such picture", 404)
        return self.dir / f"{pid}.json"

    def read(self, pid):
        p = self.path(pid)
        if p.exists():
            d = json.loads(p.read_text())           # a damaged file raises: it is never replaced by an empty one
            if d["frames_sha256"] != self.sha: raise Refused("these marks belong to another frame list")
            return d
        f = self.frames[pid]
        return dict(schema=1, picture=pid, view=f["view"], offset=f["offset"], video_frame=f["frame"], frames_sha256=self.sha, proposals_body_sha256=self.body,
                    coordinates="original 1920x1080 frame, pixel index: a whole number is the centre of a pixel", rev=0, stage="blind", skipped=False, who=[],
                    started_at=None, locked_at=None, finished_at=None, reopened=[], blind=None, marks={}, history=[])

    def write(self, d, who, kind, **more):
        t = now(); d["rev"] += 1; d["started_at"] = d["started_at"] or t; d["updated_at"] = t
        if who not in d["who"]: d["who"].append(who)
        d["history"].append(dict(n=len(d["history"]), at=t, who=who, stage=d["stage"], type=kind, **more))
        p = self.path(d["picture"]); tmp = p.with_suffix(".tmp")
        with open(tmp, "w") as f: json.dump(d, f, indent=1); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, p)

    def view(self, pid):
        """What the page gets. The proposals are left out until the feet are locked, and while they are reopened."""
        with self.guard:
            d = self.read(pid); active = FEET if d["stage"] != "check" else OTHERS
            marks = d["marks"] if d["stage"] == "check" else {j: {k: v for k, v in m.items() if k != "proposal"} for j, m in d["marks"].items()}
            return dict({k: d[k] for k in ("picture", "rev", "stage", "skipped", "locked_at", "finished_at", "reopened")}, marks=marks,
                        can_undo=self.last(d) is not None, active=active, proposals=self.prop[pid] if d["stage"] == "check" else None)

    def state(self):
        out = []
        for pid in self.order:
            v = self.view(pid); m = v["marks"].values()
            out.append(dict({k: self.frames[pid][k] for k in ("id", "view", "box", "crop")}, stage=v["stage"], skipped=v["skipped"], finished=bool(v["finished_at"]),
                            reopened=len(v["reopened"]), counts={g: {s: sum(x["status"] == s and (x["joint"] in FEET) == (g == "feet") for x in m) for s in STATUSES} for g in ("feet", "body")}))
        return dict(frames_sha256=self.sha, feet=FEET, others=OTHERS, pictures=out)

    @staticmethod
    def last(d):
        """Newest change of this stage that has not been undone, or None. Undo never reaches back past a lock or a reopening."""
        gone = {n for h in d["history"] for n in h.get("undoes", [])}
        for h in reversed(d["history"]):
            if h["type"] in ("lock", "reopen"): return None
            if h["type"] == "marks" and h["n"] not in gone: return h

    def act(self, action, q):
        with self.guard:
            pid, who = q.get("picture"), q.get("who")
            if not isinstance(who, str) or not who.strip() or len(who) > 60: raise Refused("who is marking?", 400)
            who = who.strip(); d = self.read(pid)
            if q.get("rev") != d["rev"]: raise Refused("this picture was changed in another window. Reload it, then mark again")
            getattr(self, "do_" + action)(d, who, q)
            return self.view(pid)

    def mark(self, d, who, q, joint, status, xy, origin, **more):
        m = dict(joint=joint, x=None, y=None, status=status, stage=1 if joint in FEET else 2, origin=origin, seconds=round(number(q.get("seconds"), "seconds", 0, 1e6), 2),
                 zoom=round(number(q.get("zoom"), "zoom", .01, 1000), 3), at=now(), who=who, **more)
        if status == "placed": m["x"], m["y"] = (round(float(v), 2) for v in xy)
        if joint in OTHERS: m["proposal"] = self.prop[d["picture"]][joint]
        if d["stage"] == "reopened": m["reopened_after_proposals"] = True
        return m

    def change(self, d, who, new, **more):
        """Apply {joint: mark or None}; the old marks go into the history."""
        before = {j: d["marks"].get(j) for j in new}
        for j, m in new.items():
            if m is None: d["marks"].pop(j, None)
            else: d["marks"][j] = m
        d["skipped"] = False; d["finished_at"] = None
        self.write(d, who, more.pop("type", "marks"), before=before, after=new, **more)

    def do_mark(self, d, who, q):
        j, s, o = q.get("joint"), q.get("status"), q.get("origin"); xy = None
        if j not in FEET + OTHERS or s not in STATUSES: raise Refused("unknown joint or status", 400)
        if j in FEET and d["stage"] == "check": raise Refused("the feet are locked")
        if j in OTHERS and d["stage"] != "check": raise Refused("lock the feet first")
        if s != "placed": o = "button"
        elif o == "accepted" and j in OTHERS: xy = self.prop[d["picture"]][j]          # the server's own copy, not the page's
        elif o in ("clicked", "dragged"):
            x0, y0, x1, y1 = self.frames[d["picture"]]["crop"]; xy = number(q.get("x"), "x", x0 - .5, x1 - .5), number(q.get("y"), "y", y0 - .5, y1 - .5)
        else: raise Refused("unknown origin", 400)
        self.change(d, who, {j: self.mark(d, who, q, j, s, xy, o)})

    def do_accept_rest(self, d, who, q):
        if d["stage"] != "check": raise Refused("lock the feet first")
        rest = [j for j in OTHERS if j not in d["marks"]]
        if not rest: raise Refused("nothing left to accept")
        self.change(d, who, {j: self.mark(d, who, q, j, "placed", self.prop[d["picture"]][j], "accepted", accepted_together=len(rest)) for j in rest})

    def do_undo(self, d, who, q):
        h = self.last(d)
        if h is None: raise Refused("nothing to undo in this stage")
        self.change(d, who, h["before"], type="undo", undoes=[h["n"]])

    def do_lock(self, d, who, q):
        if d["stage"] == "check": raise Refused("already locked")
        if any(j not in d["marks"] for j in FEET): raise Refused("mark all four foot points first")
        d["locked_at"] = now()
        if d["blind"] is None: d["blind"] = dict(locked_at=d["locked_at"], marks={j: dict(d["marks"][j]) for j in FEET})   # never touched again
        d["stage"] = "check"; self.write(d, who, "lock")

    def do_reopen(self, d, who, q):
        if d["stage"] != "check": raise Refused("the feet are not locked")
        d["stage"] = "reopened"; d["locked_at"] = d["finished_at"] = None; d["reopened"].append(dict(at=now(), who=who)); self.write(d, who, "reopen")

    def do_finish(self, d, who, q):
        if d["stage"] != "check" or any(j not in d["marks"] for j in OTHERS): raise Refused("some joints are still open")
        if not d["finished_at"]: d["finished_at"] = now(); d["skipped"] = False; self.write(d, who, "finish")

    def do_skip(self, d, who, q):
        if not d["finished_at"]: d["skipped"] = True; self.write(d, who, "skip")


ACTIONS = {"mark", "accept_rest", "undo", "lock", "reopen", "finish", "skip"}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg"}


def handler(store, port):
    files = {"/": HERE / "web/index.html", **{f"/{n}": HERE / "web" / n for n in ("app.js", "coords.js", "style.css")}}      # nothing else is reachable
    for i in store.order: files[f"/crops/{i}.png"] = HERE / "crops" / f"{i}.png"; files[f"/thumbs/{i}.jpg"] = HERE / "thumbs" / f"{i}.jpg"
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json"):
            if not isinstance(body, bytes): body = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

        def run(self, what):
            try:
                if self.headers.get("Host") not in hosts: raise Refused("wrong host", 403)
                what()
            except Refused as e: self.send(e.code, dict(error=str(e)))
            except (BrokenPipeError, ConnectionResetError): pass
            except Exception as e: self.send(500, dict(error=f"{type(e).__name__}: {e}")); raise

        def do_GET(self):
            def go():
                p = self.path.split("?")[0]
                if p == "/api/state": self.send(200, store.state())
                elif p.startswith("/api/picture/"): self.send(200, store.view(p.rsplit("/", 1)[1].replace("%2B", "+")))
                elif p.replace("%2B", "+") in files and files[p.replace("%2B", "+")].exists(): f = files[p.replace("%2B", "+")]; self.send(200, f.read_bytes(), TYPES[f.suffix])
                else: raise Refused("not found", 404)
            self.run(go)

        def do_POST(self):
            def go():
                a = self.path.removeprefix("/api/"); n = int(self.headers.get("Content-Length") or 0)
                if a not in ACTIONS: raise Refused("not found", 404)
                if self.headers.get("Origin", "").removeprefix("http://") not in hosts or not self.headers.get("Content-Type", "").startswith("application/json") or n > 10000: raise Refused("refused", 403)
                try: q = json.loads(self.rfile.read(n))
                except ValueError: raise Refused("not JSON", 400)
                if not isinstance(q, dict): raise Refused("not an object", 400)
                self.send(200, store.act(a, q))
            self.run(go)

        def log_message(self, *a): pass
    return H


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=PORT); ap.add_argument("--marks", default=str(HERE / "marks"), help="folder for the marks (tests use another one)"); a = ap.parse_args()
    store = Store(json.loads((HERE / "frames.json").read_text()), json.loads((HERE / "proposals.json").read_text()), a.marks)
    if not all((HERE / "crops" / f"{i}.png").exists() for i in store.order): sys.exit("the crops are missing: run  uv run -q python handmarks/select.py")
    print(f"marking page: http://127.0.0.1:{a.port}   (marks go to {a.marks}; stop with Ctrl-C)", flush=True)
    try: ThreadingHTTPServer(("127.0.0.1", a.port), handler(store, a.port)).serve_forever()
    except KeyboardInterrupt: pass


if __name__ == "__main__": main()
