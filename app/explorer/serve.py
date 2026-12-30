"""python3 app/explorer/serve.py  -> http://localhost:8780/

Serves this folder's page files and the one video, on this machine only, read-only. Knows HTTP Range, which a browser needs to jump around in a video.
"""
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEO = "/video/pulisic-bicycle-kick.mp4"
FILES = {"/": (HERE / "index.html", "text/html; charset=utf-8"), "/index.html": (HERE / "index.html", "text/html; charset=utf-8"),
         "/app.js": (HERE / "app.js", "text/javascript; charset=utf-8"), "/geometry.js": (HERE / "geometry.js", "text/javascript; charset=utf-8"),
         "/style.css": (HERE / "style.css", "text/css; charset=utf-8"), "/data.json": (HERE / "data.json", "application/json"),
         VIDEO: (HERE.parents[1] / VIDEO[1:], "video/mp4")}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self, body=True):
        path, kind = FILES.get(self.path.split("?")[0], (None, None))
        if not path or not path.is_file():
            return self.answer(404)
        size = path.stat().st_size
        a, b, code = 0, size - 1, 200
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and any(m.groups()):
            if m[1]:
                a, b = int(m[1]), min(int(m[2] or b), b)
            else:
                a = max(0, size - int(m[2]))
            if a > b:
                return self.answer(416, {"Content-Range": f"bytes */{size}"})
            code = 206
        head = {"Content-Type": kind, "Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
        if code == 206:
            head["Content-Range"] = f"bytes {a}-{b}/{size}"
        self.answer(code, head, b - a + 1)
        if not body:
            return
        with path.open("rb") as f:
            f.seek(a)
            left = b - a + 1
            try:
                while left > 0 and (chunk := f.read(min(left, 1 << 18))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):   # the browser jumped elsewhere
                self.close_connection = True

    def do_HEAD(self):
        self.do_GET(body=False)

    def answer(self, code, head=None, length=0):
        self.send_response(code)
        for k, v in (head or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(length))
        self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("http://localhost:8780/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8780), Handler).serve_forever()
