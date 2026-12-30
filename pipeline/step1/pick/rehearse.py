"""Rehearse label_shots.py against a fake local server with a fake key. No 1Password, no outside network.

    /usr/bin/python3 pipeline/step1/pick/rehearse.py
Each run is a child process in which `op` is replaced inside ask.py's own read_key (so the real key-reading code runs),
the API address points at 127.0.0.1, and any other host lookup or program launch is refused.
"""
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FAKE_KEY = "test-key-not-real-" + hashlib.sha256(b"rehearsal").hexdigest()

CHILD = r'''
import socket, subprocess, sys, types
sys.dont_write_bytecode = True
here, port, counter, key, mode = sys.argv[1:6]
sys.path.insert(0, here)
import label_shots as L
real_lookup = socket.getaddrinfo
def lookup(host, *a, **k):
    assert host == "127.0.0.1", "refused host " + str(host)
    return real_lookup(host, *a, **k)
socket.getaddrinfo = lookup
def refuse(*a, **k):
    raise AssertionError("program launch refused")
subprocess.Popen = refuse
real_load = L.load_ask
def load():
    ask = real_load()
    def run(cmd, **kw):
        assert cmd == ["op", "read", ask.KEY_REFERENCE]
        with open(counter, "a") as f:
            f.write("read\n")
        return types.SimpleNamespace(returncode=1 if mode == "locked" else 0, stdout=key + "\n", stderr="locked")
    ask.subprocess = types.SimpleNamespace(run=run, PIPE=-1)
    ask.API = "http://127.0.0.1:%s/" % port
    return ask
L.load_ask = load
def cut(job, shot, tile):  # the real one needs cv2 and a video
    path = job["sheets"] / ("refine_%d.jpg" % shot["n"])
    path.write_bytes(b"jpg refine")
    return path, [shot["start"] + k for k in range(8)]
L.refine_sheet = cut
L.importlib.util.find_spec = lambda name: True
sys.exit(L.main(sys.argv[6:]))
'''


class Server(BaseHTTPRequestHandler):
    seen, mode, cost = [], "ok", 0.001

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"][0]["text"]
        image = body["messages"][0]["content"][1]["image_url"]["url"]
        Server.seen.append({"auth": self.headers["Authorization"], "model": body["model"], "prompt": prompt,
                            "image": image.startswith("data:image/jpeg;base64,")})
        if Server.mode == "echo401":  # a server that repeats the key in a long error, across the truncation point
            return self.reply(401, ("x" * 280) + self.headers["Authorization"])
        if Server.mode == "echo200":
            content = "not json " + self.headers["Authorization"]
        elif "a whole football" in prompt:
            numbers = [int(n) for n in re.findall(r"^S(\d+) \|", prompt, re.M)]
            wrong = Server.mode == "wrong_consolidation"
            main = [] if wrong else [n for n in numbers if n != 2]
            content = "```json\n%s\n```" % json.dumps({
                "clusters": [{"id": 1, "shots": main, "action": "an overhead kick"}], "main_cluster": 1,
                "shots": [{"shot": n, "kind": "replay_main_action" if n in main else "other_action",
                           "shows_main_action": n in main, "confidence": 0.99, "reason": "r"} for n in numbers]})
        elif "8 frames" in prompt:
            content = json.dumps({"contact_tile": 5, "confidence": 0.8})
        else:  # the picture says which shot it is; shot 2 is a crowd
            crowd = base64.b64decode(image.split(",")[1]).endswith(b"shot_2")
            content = json.dumps({"description": "fans clap in the stand" if crowd else "player in white does an overhead kick",
                                  "kind": "crowd_bench" if crowd else "replay", "kick_visible": not crowd, "framing": "wide",
                                  "pitch_lines_visible": "few", "main_player_visible_fraction": 0.0 if crowd else 1.0,
                                  "contact_tile": None if crowd else 3, "slow_motion": False, "confidence": 0.9})
        self.reply(200, json.dumps({"choices": [{"message": {"content": content}}], "usage": {"cost": Server.cost}}))

    def reply(self, code, text):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(text.encode())


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    results, outputs = [], []

    def check(name, ok):
        results.append(ok)
        print(("PASS " if ok else "FAIL ") + name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def setup(name):
            out, sheets, videos = tmp / name / "out", tmp / name / "sheets", ["vidA", "vidB"]
            for v in videos:
                (out / v).mkdir(parents=True)
                (sheets / v).mkdir(parents=True)
                shots = [{"n": n, "start": n * 100, "end": n * 100 + 99, "seconds": 4.0, "motion": 0.01, "green": 0.6,
                          "line_count": 5, "line_length": 1.0, "tile_frames": [n * 100 + 8 + 16 * k for k in range(6)]}
                         for n in range(3)]
                (out / v / "shots.json").write_text(json.dumps({"shots": shots, "fps": 25.0, "source": "fake"}))
                for f in ["video"] + ["shot_%d" % n for n in range(3)]:
                    (sheets / v / (f + ".jpg")).write_bytes(("jpg " + v + " " + f).encode())
            return out, sheets

        def run(name, out, sheets, *extra, mode="ok"):
            counter = tmp / (name + ".reads")
            counter.write_text("")
            Server.seen = []
            env = {"HOME": os.environ["HOME"], "PATH": "/nonexistent", "no_proxy": "*"}
            done = subprocess.run([sys.executable, "-c", CHILD, str(HERE), str(server.server_port), str(counter), FAKE_KEY, mode,
                                   "vidA", "vidB", "--out-dir", str(out), "--sheets-dir", str(sheets)] + list(extra),
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
            outputs.append(done.stdout)
            return done, counter.read_text().count("read"), list(Server.seen)

        def shot_calls(seen):
            return [x for x in seen if "ONE shot" in x["prompt"]]

        def whole_calls(seen):
            return [x for x in seen if "a whole football" in x["prompt"]]

        out, sheets = setup("main")
        done, reads, seen = run("dry", out, sheets, "--dry-run")
        check("dry run: nothing sent, no key read, 8 calls counted, refine estimated, prompts written",
              done.returncode == 0 and not reads and not seen and "total: 8 calls" in done.stdout
              and "--refine-contact would add up to 6 calls" in done.stdout
              and (out / "vidA" / "prompts_v2" / "consolidate.md").is_file() and not (out / "cost.log").exists())

        done, reads, seen = run("first", out, sheets, "--model", "m/one", "--model", "m/two")
        check("real run: 2 videos x 2 models x (3 shots + 1 consolidation) = 16 calls",
              done.returncode == 0 and len(shot_calls(seen)) == 12 and len(whole_calls(seen)) == 4 and len(seen) == 16)
        check("one key read for the whole process", reads == 1)
        check("key sent only as the bearer header, image attached",
              bool(seen) and all(s["auth"] == "Bearer " + FAKE_KEY and s["image"] and FAKE_KEY not in s["prompt"] for s in seen))
        check("per-shot prompts are identical and carry no main action or other shot",
              len({x["prompt"] for x in shot_calls(seen)}) == 1 and "overhead kick by" not in shot_calls(seen)[0]["prompt"]
              and "player in white" not in shot_calls(seen)[0]["prompt"]
              and "main action" not in shot_calls(seen)[0]["prompt"])
        check("each consolidation comes after its shots and carries all their descriptions",
              seen[:3] == shot_calls(seen)[:3] and all(x["prompt"].count("overhead kick\"") == 2
                                                       and "fans clap" in x["prompt"] for x in whole_calls(seen)))
        labels = json.loads((out / "vidB" / "labels_v2" / "m-two.json").read_text())
        verdict = json.loads((out / "vidB" / "consolidation" / "m-two.json").read_text())
        check("answers stored per model", len(labels["shots"]) == 3 and labels["shots"]["100-199"]["contact_tile"] == 3
              and verdict["main_shots"] == [0, 1])

        done, reads, seen = run("again", out, sheets, "--model", "m/one", "--model", "m/two")
        check("resume: nothing sent, no key read", done.returncode == 0 and not seen and not reads)
        (sheets / "vidA" / "shot_1.jpg").write_bytes(b"new picture of shot_1")
        done, reads, seen = run("changed", out, sheets, "--model", "m/one")
        check("a changed sheet with the same description is asked again, only that one",
              done.returncode == 0 and len(seen) == 1 and len(shot_calls(seen)) == 1 and reads == 1)
        (sheets / "vidA" / "video.jpg").write_bytes(b"new video sheet")
        done, reads, seen = run("video", out, sheets, "--model", "m/one")
        check("a changed video sheet redoes only the consolidation", len(seen) == 1 and len(whole_calls(seen)) == 1)
        done, reads, seen = run("refine", out, sheets, "--model", "m/one", "--refine-contact")
        refined = json.loads((out / "vidA" / "refine" / "m-one.json").read_text())["shots"]
        check("--refine-contact: one call per main-action shot only, one key read",
              done.returncode == 0 and len(seen) == 4 and all("8 frames" in x["prompt"] for x in seen) and reads == 1
              and sorted(refined) == ["0-99", "100-199"] and refined["100-199"]["contact_frame"] == 104)
        done, reads, seen = run("refine2", out, sheets, "--model", "m/one", "--refine-contact")
        check("refine resumes: nothing sent", done.returncode == 0 and not seen and not reads)

        import rank as R
        result = R.rank("vidA", out, sheets)
        rows = {r["n"]: r for r in result["ranked"]}
        check("rank: refined contact used, confident crowd shot left out",
              rows[1]["contact_frame"] == 104 and result["shortlist"] == [0, 1] and not rows[2]["in_shortlist"])

        out, sheets = setup("wrong")
        Server.mode = "wrong_consolidation"
        done, reads, seen = run("wrong", out, sheets, "--model", "m/one")
        Server.mode = "ok"
        before = (out / "vidA" / "labels_v2" / "m-one.json").read_bytes()
        result = R.rank("vidA", out, sheets)
        rows = {r["n"]: r for r in result["ranked"]}
        check("wrong consolidation: per-shot descriptions stay, in the file and in the shortlist",
              before == (out / "vidA" / "labels_v2" / "m-one.json").read_bytes()
              and all(rows[n]["description"] == "player in white does an overhead kick" and rows[n]["kick_visible"]
                      and rows[n]["models"]["m/one"]["facts"]["contact_tile"] == 3 for n in (0, 1)))
        check("wrong consolidation: a 99%-sure 'other action' drops no shot with a kick seen in it",
              result["shortlist"] == [0, 1] and all(rows[n]["note"] and rows[n]["score"] >= 0.3 for n in (0, 1))
              and rows[2]["score"] < rows[0]["score"] and not rows[2]["in_shortlist"])
        shots = json.loads((out / "vidA" / "shots.json").read_text())["shots"]
        stores = R.answers(out / "vidA")
        stores["m/one"]["verdict"] = None
        check("no consolidation at all: shots still ranked from their own descriptions",
              [r["n"] for r in R.ranked(shots, stores)][-1] == 2 and len([r for r in R.ranked(shots, stores) if r["in_shortlist"]]) == 3)

        out, sheets = setup("cap")
        Server.cost = 0.30
        done, reads, seen = run("cap", out, sheets, "--model", "google/gemini-4-argon", "--cap", "0.61")
        spent = sum(json.loads(x)["cost"] for x in (out / "cost.log").read_text().splitlines())
        check("cap stops the run (spent $%.2f, %d calls)" % (spent, len(seen)),
              done.returncode == 1 and "cost cap" in done.stdout and len(seen) < 8 and spent <= 0.61)
        before = len(seen)
        done, reads, seen = run("cap2", out, sheets, "--model", "google/gemini-4-argon", "--cap", "0.61")
        check("cap holds across runs: a rerun spends nothing", before and not seen and done.returncode == 1)
        Server.cost = 0.001

        out, sheets = setup("e401")
        Server.mode = "echo401"
        done, reads, seen = run("e401", out, sheets)
        check("HTTP 401 stops at the first call, key read once", done.returncode == 1 and len(seen) == 1 and reads == 1)
        out, sheets = setup("e200")
        Server.mode = "echo200"
        done, reads, seen = run("e200", out, sheets)
        check("unparseable replies: two tries each, no endless retry", done.returncode == 1 and len(seen) == 16 and reads == 1)
        Server.mode = "ok"
        out, sheets = setup("locked")
        done, reads, seen = run("locked", out, sheets, mode="locked")
        check("refused 1Password prompt: asked once, nothing sent", done.returncode == 1 and reads == 1 and not seen)

        part = FAKE_KEY[:12]
        check("key in no output", not any(part in text for text in outputs))
        check("key in no file", not any(part.encode() in p.read_bytes() for p in tmp.rglob("*") if p.is_file()))
    server.shutdown()
    print("%d/%d passed" % (sum(results), len(results)))
    if sum(results) != len(results):
        print("\n".join(outputs))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
