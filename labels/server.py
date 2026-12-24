"""Serves the correction page and saves the corrections. Standard library only.

    python3 -B labels/server.py            then open http://127.0.0.1:8774

Every action is written at once to corrections/<picture id>.json (to a temporary file, then renamed). Copied in part from handmarks/server.py.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]      # select.py here would hide Python's own "select"
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

PORT = 8774
STATUS, STATES, BY = ("open", "done", "dropped"), ("seen", "hidden", "absent", "unsure"), ("moved", "confirmed", "model")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg"}


class Refused(Exception):
    def __init__(self, text, code=400):
        super().__init__(text)
        self.code = code


def number(v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise Refused("a number is missing or out of range")
    return v


class Store:
    def __init__(self, folder):
        P = json.loads((HERE / "proposals.json").read_text())
        self.names, self.prop = P["names"], {p["id"]: p for p in P["pictures"]}
        self.pic = {p["id"]: p for p in json.loads((HERE / "pictures.json").read_text())["pictures"]}
        self.dir, self.guard = Path(folder), threading.RLock()
        self.dir.mkdir(exist_ok=True)

    def read(self, pid):
        if pid not in self.prop:
            raise Refused("no such picture", 404)
        f = self.dir / (pid + ".json")
        return json.loads(f.read_text()) if f.exists() else None

    def state(self):
        rows = []
        for i, p in self.prop.items():
            c = self.read(i)
            rows.append(dict(id=i, clip=p["clip"], split=p["split"], queue=p["queue"], score=p["score"], status=c["status"] if c else "open", seconds=c["seconds"] if c else 0,
                             sides=((c or {}).get("sides") or {}).get("status", "open")))
        ids = lambda f: [p["id"] for p in json.loads(f.read_text())["pictures"] if p["id"] in self.prop] if f.exists() else []
        return dict(names=self.names, pictures=rows, shortlist=ids(HERE / "shortlist.json"), sides=ids(HERE / "sides_list.json"))

    def view(self, pid):
        c = self.read(pid)
        m = self.pic[pid]
        return dict(self.prop[pid], correction=c, near=m.get("near", []), **{k: m[k] for k in ("view", "offset", "crop", "scale", "sent", "box", "frame")})

    def save(self, q):
        pid = q.get("id")
        with self.guard:
            old = self.read(pid)
            if q.get("rev") != (old["rev"] if old else 0):
                raise Refused("this picture was changed in another window: reload the page", 409)
            if q.get("status") not in STATUS or not isinstance(q.get("joints"), dict) or not set(q["joints"]) <= set(self.names):
                raise Refused("bad request")
            joints, prop = {}, self.prop[pid]["joints"]
            for n, j in q["joints"].items():
                if not isinstance(j, dict) or j.get("state") not in STATES or j.get("by") not in BY or j.get("how") not in (None, "drag", "swap", "key"):
                    raise Refused("bad joint " + n)
                xy = j.get("xy")
                if not isinstance(xy, list) or len(xy) != 2:
                    raise Refused("bad position of " + n)
                joints[n] = dict(xy=[round(number(v, -400, 4000), 2) for v in xy], state=j["state"], by=j["by"], how=j.get("how"), flagged=bool(prop.get(n, {}).get("flags")))
            # The sides check says nothing about positions: the picture's own status stays as it was, the answer goes under "sides".
            status, seconds, sides = q["status"], round(number(q.get("seconds"), 0, 1e6), 1), (old or {}).get("sides")
            if q.get("sides") is not None:
                s = q["sides"]
                if not isinstance(s, dict) or any(not isinstance(s.get(k), bool) for k in ("arms", "legs", "face")):
                    raise Refused("bad sides")
                if old and old["status"] != "open":
                    raise Refused("this picture was already fully checked: reload the page", 409)
                sides = dict(status=status, seconds=seconds, positions_checked=False, swapped={k: s[k] for k in ("arms", "legs", "face")})
                status, seconds = "open", old["seconds"] if old else 0
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            what = str(q.get("action"))[:60]
            d = dict(id=pid, rev=(old["rev"] if old else 0) + 1, status=status, seconds=seconds, joints=joints,
                     started_at=old["started_at"] if old else now, updated_at=now, actions=(old["actions"] if old else []) + [dict(at=now, what=what)])
            if sides:
                d["sides"] = sides
            f = self.dir / (pid + ".json")
            tmp = f.with_suffix(".tmp")
            with open(tmp, "w") as h:
                json.dump(d, h, indent=1)
                h.flush()
                os.fsync(h.fileno())
            os.replace(tmp, f)
            return d


def handler(store, port):
    hosts = {"127.0.0.1:%d" % port, "localhost:%d" % port}
    web = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}

    class H(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "max-age=3600" if kind.startswith("image") else "no-store")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def run(self, what):
            try:
                if self.headers.get("Host") not in hosts:
                    raise Refused("wrong host", 403)
                what()
            except Refused as e:
                self.send(e.code, dict(error=str(e)))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                self.send(500, dict(error="%s: %s" % (type(e).__name__, e)))
                raise

        def do_GET(self):
            def go():
                p = self.path.split("?")[0]
                pic = re.fullmatch(r"/crops/((?:near/)?[a-z0-9_]+(?:[+-]\d+)?\.(?:png|jpg))", p)
                if p in web:
                    f = HERE / "web" / web[p]
                    self.send(200, f.read_bytes(), TYPES[f.suffix])
                elif p == "/api/state":
                    self.send(200, store.state())
                elif p.startswith("/api/picture/"):
                    self.send(200, store.view(p.rsplit("/", 1)[1]))
                elif pic and (HERE / "crops" / pic[1]).is_file():
                    f = HERE / "crops" / pic[1]
                    self.send(200, f.read_bytes(), TYPES[f.suffix])
                elif p == "/favicon.ico":
                    self.send(200, b"", "image/png")
                else:
                    raise Refused("not found", 404)
            self.run(go)

        def do_POST(self):
            def go():
                n = int(self.headers.get("Content-Length") or 0)
                if self.path != "/api/save":
                    raise Refused("not found", 404)
                if self.headers.get("Origin", "").removeprefix("http://") not in hosts or not self.headers.get("Content-Type", "").startswith("application/json") or n > 50000:
                    raise Refused("refused", 403)
                try:
                    q = json.loads(self.rfile.read(n))
                except ValueError:
                    raise Refused("not JSON")
                if not isinstance(q, dict):
                    raise Refused("not an object")
                self.send(200, store.save(q))
            self.run(go)

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--corrections", default=str(HERE / "corrections"), help="folder for the answers (tests use another one)")
    a = ap.parse_args()
    store = Store(a.corrections)
    if not all((HERE / "crops" / (i + ".png")).exists() for i in store.prop):
        sys.exit("pictures are missing: run labels/select.py pick")
    print("correction page: http://127.0.0.1:%d   (Ctrl-C stops it)" % a.port, flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", a.port), handler(store, a.port)).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
