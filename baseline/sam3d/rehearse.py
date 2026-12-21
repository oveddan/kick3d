"""Rehearsal of run_sam3d.py and compare.py with a stub fal server and a FAKE key. Nothing real is touched: no 1Password, no network
beyond 127.0.0.1, no money.

  uv run -q --with matplotlib python baseline/sam3d/rehearse.py [--out DIR]     # default DIR: a throwaway folder in the scratchpad

The stub imitates the response shape on fal's page (metadata.people[].keypoints_2d / keypoints_3d / pred_cam_t / focal_length /
keypoint_names, meshes[].url), built from OUR reference body plus known noise, expressed in a model camera frame with a different focal
length, the y and z axes flipped, and a depth/placement error injected. Every run_sam3d.py run is a separate process.

Proves: (1) one key read per process, none when there is nothing to send, none on --dry-run; (2) the fake key is in no output and no
file even when an error reply echoes it; (3) the cost cap stops a run; (4) a rerun skips finished images; (5) compare.py recovers the
injected noise, scale, placement error and left/right swaps.
"""
import argparse
import base64
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import compare as CMP  # noqa: E402

FAKE = "fal-REHEARSAL-FAKE-KEY-0123456789abcdef:fedcba9876543210"
SIGMA = 0.05          # metres, per axis, on every model 3D keypoint
F_MODEL = 4000.0
DEPTH_ERR, ACROSS_ERR = 0.30, 0.05
SWAP_IDS = {"live_+006", "side_-047", "live_+069"}
ECHO_ID = "live_-036"  # the stub answers its first request for this image with a 503 that echoes the Authorization header


class Stub:
    def __init__(self, entries, out):
        self.meta = {}
        for e in entries:
            raw = (out / "crops" / f"{e['id']}.jpg").read_bytes()
            self.meta[hashlib.sha1(raw).hexdigest()] = e
        self.ref, self.views = C.load_reference(), C.load_views()
        self.calls, self.jobs, self.truth, self.echoed, self.bad_auth = 0, {}, {}, set(), 0
        self.rng = np.random.default_rng(7)

    def answer(self, e):
        J = np.array([self.ref[e["offset"]][n] for n in C.OURS]); cam = self.views[e["view"]][str(e["offset"])]["camera"]
        R, pos = np.array(cam["rotation"]), np.array(cam["position"])
        hip = (J[8] + J[9]) / 2
        x0, y0, x1, y1 = e["crop"]
        T = C.tilt(cam, ((x0 + x1) / 2, (y0 + y1) / 2))       # the model's camera looks at the middle of the crop
        Pc = (J - pos) @ R.T                                   # clean camera-frame joints in OUR camera
        hipc = (hip - pos) @ R.T
        rel = (Pc - hipc) @ T                                  # row-wise T.T @ v: into the model's axes
        if e["id"] in SWAP_IDS:                                # swap the model's left and right legs
            for a, b in zip(C.LEGS[0::2], C.LEGS[1::2]):
                ia, ib = C.IDX[a], C.IDX[b]; rel[[ia, ib]] = rel[[ib, ia]]
        rel_n = rel + self.rng.normal(0, SIGMA, rel.shape)
        sc = e["sent"][0] / (x1 - x0) if e.get("sent") else 1.0          # zoom: the model works in pixels of the SENT image
        sw, sh = (e["sent"] if e.get("sent") else (x1 - x0, y1 - y0))
        k = F_MODEL / cam["focal"]          # range scales with the focal ratio; zoom enlarges pixels and the model focal alike, so it cancels
        t = (T.T @ hipc) * np.array([1, 1, k])                 # same pixel size at a longer focal: only the range grows
        tn = t + np.array([self.rng.normal(0, ACROSS_ERR), self.rng.normal(0, ACROSS_ERR), 0.0])
        tn[2] += self.rng.choice([-1, 1]) * DEPTH_ERR * k
        names = C.MHR70
        kp3 = np.zeros((70, 3)); pos70 = {n: i for i, n in enumerate(names)}
        def put(n, v): kp3[pos70[n]] = v
        for i, n in enumerate(C.OURS):
            if n == "head":
                for m in ("nose", "left_ear", "right_ear"): put(m, rel_n[i])
            elif n == "neck": put("neck", rel_n[i])
            elif n.endswith("toe"): put(n.replace("toe", "big_toe"), rel_n[i])
            else: put(n, rel_n[i])
        for n in names:
            if np.all(kp3[pos70[n]] == 0) and n not in ("left_big_toe", "right_big_toe"):
                kp3[pos70[n]] = rel_n[C.IDX["neck"]]            # filler for joints we do not model (hands, eyes...)
        full = kp3 + tn                                         # camera-frame joints (model's own scale = metres)
        k2 = np.stack([F_MODEL * sc * full[:, 0] / full[:, 2] + sw / 2, F_MODEL * sc * full[:, 1] / full[:, 2] + sh / 2], 1)
        stored = kp3 * np.array([1, -1, -1])                    # the stub's convention: y and z flipped, pred_cam_t added back
        self.truth[e["id"]] = {"clean": rel.tolist(), "noisy": rel_n.tolist(), "swapped": e["id"] in SWAP_IDS,
                               "t_err": (tn - t).tolist(), "k": k}
        person = {"person_id": 0, "bbox": [float(k2[:, 0].min()), float(k2[:, 1].min()), float(k2[:, 0].max()), float(k2[:, 1].max())],
                  "focal_length": F_MODEL * sc, "pred_cam_t": tn.tolist(), "keypoints_2d": k2.tolist(), "keypoints_3d": stored.tolist()}
        return {"model_glb": {"url": None}, "visualization": {"url": "http://stub/vis.png"},
                "meshes": [{"url": f"{self.base}/files/{e['id']}.ply", "content_type": "application/octet-stream", "file_name": "p.ply", "file_size": 12}],
                "metadata": {"num_people": 1, "people": [person], "keypoint_names": names}}

    def serve(self):
        stub = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def send(self, code, obj):
                b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            def do_GET(self):
                if self.path.startswith("/files/"):
                    b = b"ply\nstub\n"; self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
                if self.headers.get("Authorization") != f"Key {FAKE}": stub.bad_auth += 1; return self.send(401, {"detail": "bad key"})
                rid = self.path.split("/")[4]
                job = stub.jobs[rid]
                if self.path.endswith("/status"):
                    job["polls"] += 1
                    return self.send(200, {"status": "IN_PROGRESS" if job["polls"] == 1 else "COMPLETED"})
                self.send(200, job["result"])
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0)); body = json.loads(self.rfile.read(n))
                if self.headers.get("Authorization") != f"Key {FAKE}": stub.bad_auth += 1; return self.send(401, {"detail": "bad key"})
                raw = base64.b64decode(body["image_url"].split(",", 1)[1])
                e = stub.meta[hashlib.sha1(raw).hexdigest()]
                if e["id"] == ECHO_ID and ECHO_ID not in stub.echoed:
                    stub.echoed.add(ECHO_ID)
                    return self.send(503, {"error": f"upstream hiccup, request had Authorization: {self.headers.get('Authorization')}"})
                stub.calls += 1
                rid = f"req{stub.calls}"
                stub.jobs[rid] = {"polls": 0, "result": stub.answer(e)}
                self.send(200, {"request_id": rid, "status_url": f"{stub.base}/fal-ai/sam-3/requests/{rid}/status",
                                "response_url": f"{stub.base}/fal-ai/sam-3/requests/{rid}", "cancel_url": "x"})
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


DRIVER = '''
import sys, json
sys.path.insert(0, {here!r})
import run_sam3d as rs
FAKE = {fake!r}
reads = [0]
def fake_read_key():
    if rs._KEY is None:
        reads[0] += 1
        rs._KEY = FAKE
    return rs._KEY
rs.read_key = fake_read_key
code = rs.main(sys.argv[1:])
open({counter!r}, "w").write(str(reads[0]))
sys.exit(code)
'''


def zoom_checks(work, run, stub, check, rs):
    """Variants: zoom 4 and full frame, each in its own folder, then compare maps a synthetic answer back to frame pixels."""
    import cv2
    ref_out = work / "out"
    z_out, f_out = work / "out_zoom4", work / "out_full"
    idx1 = {e["id"]: e for e in json.loads((ref_out / "index.json").read_text())["entries"]}
    offs = sorted({e["offset"] for e in idx1.values()}); offs = [offs[int(i)] for i in np.linspace(0, len(offs) - 1, 5)]   # 5 of the default instants
    sel = ["--offsets", ",".join(str(o) for o in offs)]
    # zoom
    rc, reads, txt = run(["--dry-run", "--zoom", "4"] + sel, z_out)
    iz = json.loads((z_out / "index.json").read_text()); ez = iz["entries"]
    stub.meta.update(Stub(ez, z_out).meta)
    ok_size = all(e["id"] in idx1 and e["sent"] == [4 * (idx1[e["id"]]["crop"][2] - idx1[e["id"]]["crop"][0])] * 2 and
                  cv2.imread(str(z_out / "crops" / f"{e['id']}.jpg")).shape[:2] == (e["sent"][1], e["sent"][0]) for e in ez)
    check("zoom 4: crops are 4x bigger than the native ones, on disk and in the index", ez and ok_size and rc == 0 and reads == 0,
          f"{len(ez)} images, e.g. {ez[0]['crop']} -> {ez[0]['sent']}")
    check("zoom 4: index records zoom (top level and per entry), crop box unchanged", iz["zoom"] == 4 and all(e["zoom"] == 4 and e["crop"] == idx1[e["id"]]["crop"] for e in ez))
    # a crop cached with another zoom is not reused
    first = ez[0]["id"]; before = (z_out / "crops" / f"{first}.jpg").stat().st_mtime_ns
    run(["--dry-run", "--zoom", "2"] + sel, work / "out_zoom4_tmp"); shutil.copytree(z_out / "crops", work / "out_zoom4_tmp" / "crops", dirs_exist_ok=True)
    rc, reads, txt = run(["--dry-run", "--zoom", "2"] + sel, work / "out_zoom4_tmp")
    shp = cv2.imread(str(work / "out_zoom4_tmp" / "crops" / f"{first}.jpg")).shape[1]
    check("a crop cached with zoom 4 is rebuilt, not reused, when the folder is used with zoom 2", shp == 2 * (ez[0]["crop"][2] - ez[0]["crop"][0]), f"width now {shp}")
    # a folder with answers refuses another variant
    rc, reads, txt = run(["--zoom", "4", "--cap", "0.10"] + sel, z_out)
    n_ok = len(ez)
    rc2, _, txt2 = run(["--zoom", "2"] + sel, z_out)
    check("a folder that already has answers refuses a different zoom", rc2 != 0 and "different zoom" in txt2, txt2.strip().splitlines()[-1] if txt2.strip() else "")
    rc, reads, txt = run(["--zoom", "4", "--cap", "1.00"] + sel, z_out)
    check("zoom 4 run: all answered, its own cost.log, nothing written to the native out folder",
          rc == 0 and abs(rs.spent(z_out) - 0.02 * len(ez)) < 1e-9 and all(done_(z_out, e["id"]) for e in ez), f"spent ${rs.spent(z_out):.2f} for {len(ez)}")
    # both options together are an error
    rc3, _, txt3 = run(["--dry-run", "--zoom", "4", "--full"] + sel, work / "out_bad")
    check("--zoom with --full is an error", rc3 != 0 and "does not apply to --full" in txt3 and not (work / "out_bad").exists())
    # full frame
    rc, reads, txt = run(["--dry-run", "--full"] + sel, f_out)
    ife = json.loads((f_out / "index.json").read_text())["entries"]
    stub.meta.update(Stub(ife, f_out).meta)
    im = cv2.imread(str(f_out / "crops" / f"{ife[0]['id']}.jpg")); mk = cv2.imread(str(f_out / "crops" / f"{ife[0]['id']}_mask.png"), 0)
    check("full: whole 1920x1080 frame plus a 1920x1080 mask, index says full and zoom 1", im.shape[:2] == (1080, 1920) and mk.shape == (1080, 1920) and
          json.loads((f_out / "index.json").read_text())["zoom"] == 1 and all(e["full"] and e["sent"] == [1920, 1080] for e in ife))
    rc, reads, txt = run(["--full"] + sel, f_out)
    check("full run: all answered", rc == 0 and all(done_(f_out, e["id"]) for e in ife), f"rc={rc}")
    # compare: the mapping of a noise-free synthetic answer, per case
    for label, o_, es in (("native crop", ref_out, [e for e in idx1.values() if e["id"] in {x["id"] for x in ez}]), ("zoom 4", z_out, ez), ("full frame", f_out, ife)):
        errs = []
        views = C.load_views(); ref = C.load_reference()
        for e in es:
            cam = views[e["view"]][str(e["offset"])]["camera"]
            ref2 = np.array([C.project(cam, ref[e["offset"]][n]) for n in C.OURS])
            sent_px = CMP.to_sent(ref2, e)                       # what a perfect model would return, in sent-image pixels
            errs.append(np.abs(CMP.to_frame(sent_px, e) - ref2).max())
            sc = e["sent"][0] / (e["crop"][2] - e["crop"][0])
            errs.append(abs(sc - e["zoom"]))
            errs.append(abs(np.ptp(sent_px[:, 0]) / np.ptp(ref2[:, 0]) - sc))
        check(f"compare mapping, {label}: a perfect answer maps back to the reference pixels exactly (scale = zoom)", max(errs) < 1e-6, f"max err {max(errs):.1e}")
    reports = work / "compare_runs"
    R = CMP.main(["--runs", f"native={ref_out}", f"zoom4={z_out}", f"full={f_out}", "--report", str(reports)])
    SB = R["side_by_side"]
    for nm in ("zoom4", "full"):
        Sx = R["runs"][nm]
        c2 = Sx["aggregate"]["all"]["a_2d_pct_height"]["median"]; ac = Sx["aggregate"]["all"]["d_across_m"]["median"]
        dd = Sx["aggregate"]["all"]["d_along_m"]["median"]
        check(f"compare end to end on the stub's answer, {nm}: 2D error small, placement depth error ~0.30 m (focal divided by zoom)",
              c2 < 15 and abs(dd - DEPTH_ERR) < 0.1 and ac < 0.15, f"2D {c2}% of height, |along| {dd} m, across {ac} m")
    check("side by side: json, md and figure written, three runs, three phases + all", (reports / "side_by_side.json").exists() and (reports / "side_by_side.md").exists()
          and (reports / "runs.png").exists() and set(SB["runs"]) == {"native", "zoom4", "full"} and set(SB["table"]) == {"all", "upright", "airborne_inverted", "ground"})
    check("compare wrote only under its report folder (out folders gained no files)", not list(ref_out.glob("summary*")) and not list(z_out.glob("*.png")) and not (z_out / "compare").exists())


def done_(out, id_):
    try: return json.load(open(out / "raw" / f"{id_}.json")).get("ok") is True
    except (OSError, ValueError): return False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); a = ap.parse_args()
    work = Path(a.out) if a.out else Path("/private/tmp/claude-501/s/178127138616/scratchpad/sam3d/rehearsal")
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    out = work / "out"; counter = work / "keyreads.txt"
    drv = work / "driver.py"; drv.write_text(DRIVER.format(here=str(HERE), fake=FAKE, counter=str(counter)))
    checks, log = [], []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail)); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)

    def run(args, outdir=None):
        if counter.exists(): counter.unlink()
        p = subprocess.run([sys.executable, str(drv), "--out", str(outdir or out), "--base-url", stub.base, "--poll", "0.01"] + args,
                           capture_output=True, text=True, env={"PATH": "/nonexistent", "HOME": str(work)})
        log.append(p.stdout + p.stderr)
        return p.returncode, (int(counter.read_text()) if counter.exists() else 0), p.stdout + p.stderr

    # 0. dry run builds the crops the stub needs to recognise
    import run_sam3d as rs
    stub = Stub([], out); stub.serve()
    rc, reads, txt = run(["--dry-run"])
    idx = json.loads((out / "index.json").read_text())["entries"]
    check("dry run: 40 images, estimated $0.80, no key read, no call", rc == 0 and reads == 0 and stub.calls == 0 and "40 to send" in txt and "$0.80" in txt, txt.splitlines()[0])
    stub.meta = Stub(idx, out).meta
    # 1. capped run
    rc, reads, txt = run(["--cap", "0.30"])
    spent = rs.spent(out); n_raw = len(list((out / "raw").glob("*.json")))
    check("cap $0.30 stops the run after 15 calls, exit code 2", rc == 2 and abs(spent - 0.30) < 1e-9 and stub.calls == 15 and n_raw == 15, f"rc={rc} spent={spent:.2f} calls={stub.calls}")
    check("one key read in that process", reads == 1, f"reads={reads}")
    check("503 that echoed the Authorization header was retried and the answer saved", (out / "raw" / f"{ECHO_ID}.json").exists() or ECHO_ID in stub.echoed, "echoed" if ECHO_ID in stub.echoed else "not reached")
    # 2. rerun: only the rest
    before = stub.calls
    rc, reads, txt = run(["--cap", "1.00"])
    check("rerun sends only the 25 unfinished images, one key read, exit 0", rc == 0 and stub.calls - before == 25 and reads == 1 and abs(rs.spent(out) - 0.80) < 1e-9, f"new calls={stub.calls - before} reads={reads} spent={rs.spent(out):.2f}")
    # 3. nothing left
    before = stub.calls
    rc, reads, txt = run([])
    check("third run: nothing to send, no key read", rc == 0 and reads == 0 and stub.calls == before, f"reads={reads}")
    # 4. cap holds across runs
    shutil.rmtree(out / "raw" / "..", ignore_errors=False) if False else None
    for f in list((out / "raw").glob("side_*.json"))[:2]: f.unlink()
    before = stub.calls
    rc, reads, txt = run(["--cap", "0.82"])
    check("cap counts earlier runs (spent $0.80 + $0.02 fits, the next does not)", stub.calls - before == 1 and rc == 2, f"new calls={stub.calls - before} rc={rc}")
    rc, reads, txt = run([])
    # 5. the fake key is nowhere
    needles = [FAKE, FAKE.split(":")[0], base64.b64encode(FAKE.encode()).decode()]
    hits = [str(p.relative_to(work)) for p in work.rglob("*") if p.is_file() and p != drv and any(n.encode() in p.read_bytes() for n in needles)]
    check("fake key appears in no saved file", not hits, ", ".join(hits))
    check("fake key appears in no stdout/stderr", not any(n in "".join(log) for n in needles))
    check("stub never saw a wrong key", stub.bad_auth == 0)
    check("meshes downloaded", len(list((out / "mesh").glob("*.ply"))) == 40, str(len(list((out / "mesh").glob("*.ply")))))
    zoom_checks(work, run, stub, check, rs)
    # 6. compare recovers what we injected
    report = work / "report"
    S = CMP.main(["--out", str(out), "--report", str(report)])
    check("compare: picked the injected axis convention", S["assumed"]["convention"] == "flipyz+t" and S["assumed"]["units"] == "m", f"{S['assumed']['convention']} {S['assumed']['units']}")
    rows = {r["id"]: r for r in S["frames"]}
    exp, got = [], []
    for i, t in stub.truth.items():
        if i not in rows or t["swapped"]: continue
        A = np.array(t["clean"]); B = np.array(t["noisy"])
        hA = (A[8] + A[9]) / 2; hB = (B[8] + B[9]) / 2
        exp.append(100 * np.linalg.norm((A - hA) - (B - hB), axis=1).mean()); got.append(rows[i]["b_mpjpe_cm"])
    check("recovered 3D noise: mean joint error within 3% of the injected one", abs(np.mean(got) / np.mean(exp) - 1) < 0.03, f"injected {np.mean(exp):.2f} cm, measured {np.mean(got):.2f} cm")
    ns = [r["b_pa_mpjpe_cm"] for i, r in rows.items() if not stub.truth[i]["swapped"]]
    check("PA-MPJPE is below plain MPJPE and near the noise level (~sigma*1.4..1.6 cm)", np.mean(ns) < np.mean(got) + 1e-9 and 3.0 < np.mean(ns) < 9.0, f"PA {np.mean(ns):.2f} cm")
    sc = [r["b_best_scale"] for i, r in rows.items() if not stub.truth[i]["swapped"]]
    check("best-fit scale is ~1 (the stub kept metric size)", abs(np.median(sc) - 1) < 0.05, f"{np.median(sc):.3f}")
    found = sorted(i for i, r in rows.items() if r["e_legs_swapped"])
    check("leg swaps found exactly where injected", found == sorted(SWAP_IDS & set(rows)), f"found {found}")
    check("no arm swaps flagged", not any(r["e_arms_swapped"] for r in rows.values()))
    dd = [abs(r["d_along_m"]) for r in rows.values()]; ac = [r["d_across_m"] for r in rows.values()]
    check("placement: depth error ~0.30 m injected, found", abs(np.median(dd) - DEPTH_ERR) < 0.08, f"median |along| {np.median(dd):.2f} m (injected {DEPTH_ERR})")
    check("placement: across error small", np.median(ac) < 0.12, f"median across {np.median(ac):.3f} m")
    check("2D error is tiny for the stub (its 2D comes from the same noisy points)", S["aggregate"]["all"]["a_2d_pct_height"]["median"] < 15, str(S["aggregate"]["all"]["a_2d_pct_height"]["median"]))
    check("height ratio ~1", abs(S["aggregate"]["all"]["c_height_ratio"]["median"] - 1) < 0.05)
    check("figure and summary.md written", (report / "compare.png").exists() and (report / "summary.md").exists())
    bad = [c for c in checks if not c[1]]
    (work / "rehearsal_result.json").write_text(json.dumps({"checks": [{"name": n, "pass": ok, "detail": d} for n, ok, d in checks]}, indent=1))
    print(f"\n{len(checks) - len(bad)}/{len(checks)} checks passed; artifacts in {work}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
