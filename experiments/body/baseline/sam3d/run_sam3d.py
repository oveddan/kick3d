"""Send crops of Pulisic to Meta's SAM 3D Body on fal.ai (model id fal-ai/sam-3/3d-body) and keep every raw answer.

  uv run -q python experiments/body/baseline/sam3d/run_sam3d.py --dry-run          # writes the crops and prints the count and estimated cost; no key, no network
  uv run -q python experiments/body/baseline/sam3d/run_sam3d.py                    # THE RUN: one 1Password prompt, then one call per image (default 40 images, cap $1.00)
  options: --view live,side | --offsets -60,-20,0,30 | --offsets -20:10 | --offsets all | --n 20 --range -110 90
           --full (whole 1080p frame, plus a rectangle mask over him as the only way the API takes "a box") | --cap 1.00 | --est 0.02
           --zoom 4 (enlarge each padded crop 4x with Lanczos before sending; not with --full) | --send data-uri|storage | --glb | --pad 0.35 | --out DIR
Variants must each have their own --out (crops, raw answers, cost.log and cap are per folder), e.g. out_zoom4, out_full.

Key handling (same approach as training/dataset/upload_roboflow.py): read ONCE per process, only when the first call is about to be made, from
the 1Password item named by KICK3D_OP_FAL_ITEM and KICK3D_OP_FAL_ACCOUNT (field "credential") with `op item get ... --fields credential --reveal`.
It is held in a module variable only: never printed, never written, never in the environment or on a command line (it goes in the
Authorization header), and every byte written to stdout/stderr or to disk is scrubbed of it.

Cost cap: a call is only made while (dollars logged in out/cost.log + the estimate for that call) <= --cap, so the cap holds across
reruns. A call is logged when fal accepts the request (it may be billed even if we later fail to read the answer). Resumable: an image
whose raw answer is saved with ok=true is skipped. Exit code 0 only when every selected image has an answer; 2 if the cap stopped it.

Outputs under out/: crops/*.jpg, index.json (what each image is: view, offset, source frame, crop box), raw/<id>.json (the complete
answer, scrubbed), mesh/<id>_<n>.ply (and .glb with --glb), cost.log.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OP = "/opt/homebrew/bin/op"
OP_ITEM = os.environ.get("KICK3D_OP_FAL_ITEM", "")
OP_ACCOUNT = os.environ.get("KICK3D_OP_FAL_ACCOUNT", "")
OP_FIELD = "credential"
MODEL = "fal-ai/sam-3/3d-body"
BASE = "https://queue.fal.run"
EST_PER_CALL = 0.02     # fal's page: "$0.02 per unit"; what a unit is is not defined there; we assume one image = one unit
VIDEO = C.ROOT / "video" / "pulisic-bicycle-kick.mp4"

_KEY = None
KEY_READS = 0


# ---------------------------------------------------------------- key and scrubbing
def read_key() -> str:
    global _KEY, KEY_READS
    if _KEY is not None:
        return _KEY
    unset = [name for name in ("KICK3D_OP_FAL_ITEM", "KICK3D_OP_FAL_ACCOUNT") if not os.environ.get(name)]
    if unset:
        raise SystemExit(f"set {' and '.join(unset)} to name the 1Password item that holds the key (see tools/keyhelper/README.md)")
    KEY_READS += 1
    r = subprocess.run([OP, "item", "get", OP_ITEM, "--account", OP_ACCOUNT, "--fields", OP_FIELD, "--reveal"],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"op could not read '{OP_ITEM}' ({OP_FIELD}) from {OP_ACCOUNT}: {r.stderr.strip()}")
    key = r.stdout.strip()
    if not key:
        raise SystemExit(f"1Password item '{OP_ITEM}' has an empty '{OP_FIELD}' field")
    _KEY = key
    return key


def helper():
    """tools/keyhelper/client.py when KICK3D_KEYHELPER is set and a helper there holds the fal key, else None (then the key comes from `op`, as before)."""
    if not os.environ.get("KICK3D_KEYHELPER"):
        return None
    d = str(Path(__file__).resolve().parents[4] / "tools" / "keyhelper")
    if d not in sys.path:
        sys.path.append(d)
    import client
    return client if client.available("fal") else None


def scrub(text):
    text = str(text)
    if _KEY:
        for v in {_KEY, urllib.parse.quote(_KEY), urllib.parse.quote_plus(_KEY), base64.b64encode(_KEY.encode()).decode()}:
            text = text.replace(v, "***")
    return text


class _Scrub:
    def __init__(self, inner): self._inner = inner
    def write(self, s): return self._inner.write(scrub(s))
    def flush(self): self._inner.flush()
    def __getattr__(self, n): return getattr(self._inner, n)


def install_scrubbing():
    if not isinstance(sys.stdout, _Scrub):
        sys.stdout, sys.stderr = _Scrub(sys.stdout), _Scrub(sys.stderr)


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- selection
def parse_offsets(spec, available):
    if spec in (None, ""):
        return None
    if spec == "all":
        return sorted(available)
    if ":" in spec and "," not in spec:
        a, b = (int(x) for x in spec.split(":"))
        return [o for o in sorted(available) if a <= o <= b]
    return [int(x) for x in spec.split(",") if x.strip()]


def select(args, ref, views):
    """-> list of (view, offset) pairs. Only offsets whose camera verdict is 'good' in that view and that have a full reference body."""
    lo, hi = args.range
    vlist = [v.strip() for v in args.view.split(",") if v.strip()]
    good = {v: {int(o) for o, e in views[v].items() if e.get("verdict") == "good" and int(o) in ref} for v in vlist}
    if args.offsets:
        want = parse_offsets(args.offsets, set().union(*good.values()) & set(range(lo, hi + 1)))
    else:
        base = sorted(set(good[vlist[0]]) | set().union(*good.values()))
        base = [o for o in base if lo <= o <= hi]
        want = sorted({min(base, key=lambda o: abs(o - t)) for t in np.linspace(lo, hi, args.n)})
    return [(v, o) for v in vlist for o in want if o in good[v]]


def crop_box(J, cam, pad, full=False):
    pts = [C.project(cam, J[n]) for n in C.OURS]
    if any(p is None for p in pts):
        return None
    P = np.array(pts); lo, hi = P.min(0), P.max(0)
    if full:
        return [0, 0, 1920, 1080], [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]
    w, h = hi - lo
    side = int(round(min(1080, max(256, max(w, h) * (1 + 2 * pad)))))
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    x0 = int(np.clip(round(cx - side / 2), 0, 1920 - side)); y0 = int(np.clip(round(cy - side / 2), 0, 1080 - side))
    return [x0, y0, x0 + side, y0 + side], [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]


def sent_size(crop, zoom):
    return [int(round((crop[2] - crop[0]) * zoom)), int(round((crop[3] - crop[1]) * zoom))]


def cached_ok(f, size):
    """A crop already on disk is reused only if it has exactly the pixel size this run would make (so another --zoom or --pad is never reused)."""
    import cv2
    if not f.exists():
        return False
    im = cv2.imread(str(f))
    return im is not None and [im.shape[1], im.shape[0]] == list(size)


def make_crops(args, entries, out):
    import cv2
    (out / "crops").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    for e in entries:
        f = out / "crops" / f"{e['id']}.jpg"
        if cached_ok(f, e["sent"]) and (not args.full or (out / "crops" / f"{e['id']}_mask.png").exists()):
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, e["frame"])
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"could not read video frame {e['frame']}")
        x0, y0, x1, y1 = e["crop"]
        crop = img[y0:y1, x0:x1]
        if args.zoom != 1:
            crop = cv2.resize(crop, tuple(e["sent"]), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(f), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if args.full:   # "white = person" rectangle over his joint box (+8 px): the only box-like prompt the API has
            m = np.zeros(img.shape[:2], np.uint8); b = e["person_box"]
            m[max(0, int(b[1]) - 8):int(b[3]) + 8, max(0, int(b[0]) - 8):int(b[2]) + 8] = 255
            cv2.imwrite(str(out / "crops" / f"{e['id']}_mask.png"), m)
    cap.release()


def check_folder(args, out):
    """Refuse to mix variants: a folder that already holds answers made with another zoom / full / pad is not reused."""
    f = out / "index.json"
    if not f.exists():
        return
    try: old = json.loads(f.read_text())
    except ValueError: return
    answered = any(done(out, e["id"]) for e in old.get("entries", []))
    mine = {"zoom": float(args.zoom), "full": bool(args.full), "pad": float(args.pad)}
    theirs = {"zoom": float(old.get("zoom", 1.0)), "full": bool(old.get("full", False)), "pad": old.get("pad")}   # older indexes have no pad: not checked
    diff = [k for k in mine if theirs[k] is not None and theirs[k] != mine[k]]
    if diff and answered:
        raise SystemExit(f"{out} already holds answers made with a different {', '.join(diff)}; use another --out folder for this variant")


def plan(args, out):
    ref, views = C.load_reference(), C.load_views()
    check_folder(args, out)
    entries = []
    for v, o in select(args, ref, views):
        ce = views[v][str(o)]
        box = crop_box(ref[o], ce["camera"], args.pad, args.full)
        if box is None:
            continue
        entries.append({"id": f"{v}_{o:+04d}", "view": v, "offset": o, "frame": int(ce["frame"]), "crop": box[0],
                        "person_box": box[1], "full": bool(args.full), "zoom": float(args.zoom),
                        "sent": sent_size(box[0], args.zoom), "verdict": ce["verdict"]})
    out.mkdir(parents=True, exist_ok=True)
    make_crops(args, entries, out)
    (out / "index.json").write_text(json.dumps({"model": MODEL, "full": bool(args.full), "zoom": float(args.zoom), "pad": float(args.pad), "entries": entries}, indent=1))
    return entries


# ---------------------------------------------------------------- fal
class Fal:
    def __init__(self, base, send, poll):
        self.base, self.send, self.poll = base.rstrip("/"), send, poll

    def _req(self, method, url, body=None, timeout=120):
        K = helper()
        h = {"Accept": "application/json"} if K else {"Authorization": f"Key {read_key()}", "Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode(); h["Content-Type"] = "application/json"
        if K:                          # the helper adds the key; it does not follow redirects
            try: st, _, raw = K.request(method, url, h, data, timeout)
            except K.KeyHelperError as ex:   # as a status, so that a job already accepted still gets its cost.log line
                return 599, {"error_text": scrub(ex)[:2000]}
            if st < 300:
                return st, json.loads(raw or b"{}")
            txt = scrub(raw.decode("utf8", "replace"))
            try: return st, json.loads(txt)
            except ValueError: return st, {"error_text": txt[:2000]}
        rq = urllib.request.Request(url, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(rq, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as ex:
            txt = scrub(ex.read().decode("utf8", "replace"))
            try: return ex.code, json.loads(txt)
            except ValueError: return ex.code, {"error_text": txt[:2000]}

    def file_ref(self, path, ctype):
        raw = Path(path).read_bytes()
        if self.send == "data-uri":    # NOT confirmed by fal's page for this model; widely supported by fal endpoints. See README.
            return f"data:{ctype};base64," + base64.b64encode(raw).decode()
        # "storage": fal's own upload (initiate -> PUT -> file_url). Endpoint taken from fal's client libraries, not from this model's page; untested.
        st, d = self._req("POST", "https://rest.alpha.fal.ai/storage/upload/initiate?storage_type=fal-cdn-v3",
                          {"content_type": ctype, "file_name": Path(path).name})
        if st >= 300 or "upload_url" not in d:
            raise RuntimeError(f"storage initiate failed: {st} {scrub(json.dumps(d))[:300]}")
        rq = urllib.request.Request(d["upload_url"], data=raw, headers={"Content-Type": ctype}, method="PUT")
        urllib.request.urlopen(rq, timeout=120).read()
        return d["file_url"]

    def call(self, inputs):
        """-> (ok, record). One submit, then poll status_url, then GET response_url, the URLs exactly as fal returned them."""
        st, sub = self._req("POST", f"{self.base}/{MODEL}", inputs)
        rec = {"submit_status": st, "submit": sub}
        if st >= 300 or "status_url" not in sub:
            return False, rec, st
        rec["accepted"] = True
        t0 = time.time()
        while True:
            s2, status = self._req("GET", sub["status_url"])
            rec["status"] = status
            if s2 >= 300:
                return False, rec, s2
            if status.get("status") == "COMPLETED":
                break
            if time.time() - t0 > 600:
                rec["error"] = "timeout waiting for COMPLETED"
                return False, rec, 599
            time.sleep(self.poll)
        s3, res = self._req("GET", sub.get("response_url") or sub["status_url"].replace("/status", ""))
        rec["result_status"] = s3
        rec["result"] = res
        return s3 < 300 and "metadata" in res, rec, s3


def spent(out):
    f = out / "cost.log"
    return sum(json.loads(l)["cost"] for l in open(f) if l.strip()) if f.exists() else 0.0


def done(out, id_):
    f = out / "raw" / f"{id_}.json"
    try: return json.load(open(f)).get("ok") is True
    except (OSError, ValueError): return False


def fetch_file(url, dest):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "*/*"}), timeout=120) as r:   # public CDN url: no key sent
            dest.write_bytes(r.read())
        return True
    except Exception as ex:   # noqa: BLE001
        say(f"  could not download {dest.name}: {scrub(ex)}")
        return False


def file_urls(v):
    if isinstance(v, dict): return [v.get("url")] if v.get("url") else []
    if isinstance(v, str): return [v]
    if isinstance(v, list): return [u for x in v for u in file_urls(x)]
    return []


def save_meshes(args, out, id_, result):
    (out / "mesh").mkdir(exist_ok=True)
    for i, u in enumerate(file_urls(result.get("meshes"))):
        fetch_file(u, out / "mesh" / f"{id_}_{i}.ply")
    if args.glb:
        for u in file_urls(result.get("model_glb")):
            fetch_file(u, out / "mesh" / f"{id_}.glb")


def run(args, log=say):
    out = Path(args.out)
    entries = plan(args, out)
    est = float(args.est)
    todo = [e for e in entries if not done(out, e["id"])]
    log(f"selected {len(entries)} images ({', '.join(sorted({e['view'] for e in entries}))}); {len(entries) - len(todo)} already answered; "
        f"{len(todo)} to send; estimated cost of those: ${len(todo) * est:.2f} (cap ${args.cap:.2f}, ${spent(out):.2f} already logged)")
    if args.dry_run:
        log(f"dry run: crops and index.json written under {out}; nothing sent, no key read")
        return 0
    if not todo:
        log("nothing to do")
        return 0
    fal = Fal(args.base_url, args.send, args.poll)
    (out / "raw").mkdir(exist_ok=True)
    failed, capped = 0, False
    for e in todo:
        if spent(out) + est > args.cap + 1e-9:
            log(f"cap ${args.cap:.2f} reached (${spent(out):.2f} logged): stopping before {e['id']}")
            capped = True
            break
        if not helper():
            read_key()
        inputs = {"image_url": fal.file_ref(out / "crops" / f"{e['id']}.jpg", "image/jpeg"),
                  "export_meshes": True, "include_3d_keypoints": True, "include_mhr_params": args.mhr}
        if e["full"] or (out / "crops" / f"{e['id']}_mask.png").exists():   # crop mode: a mask placed beside the crop (see body_mask.py) is sent too
            inputs["mask_url"] = fal.file_ref(out / "crops" / f"{e['id']}_mask.png", "image/png")
        for attempt in range(2):
            ok, rec, code = fal.call(inputs)
            if rec.get("accepted"):
                with open(out / "cost.log", "a") as f:
                    f.write(json.dumps({"id": e["id"], "cost": est, "t": round(time.time())}) + "\n")
            if ok or code in (400, 401, 402, 403, 404, 405, 422) or spent(out) + est > args.cap + 1e-9:
                break
            time.sleep(2)
        if code in (401, 403):
            log(f"{e['id']}: HTTP {code}, the key was refused; stopping")
            failed += 1
            break
        if code == 402:
            log(f"{e['id']}: HTTP 402, fal says payment/credit is needed; stopping")
            failed += 1
            break
        rec = json.loads(scrub(json.dumps({**rec, "inputs": {k: ("<data uri or url>" if k.endswith("_url") else v) for k, v in inputs.items()}})))
        (out / "raw" / f"{e['id']}.json").write_text(json.dumps({"id": e["id"], "ok": bool(ok), "http": code, **rec}, indent=1))
        if ok:
            save_meshes(args, out, e["id"], rec["result"])
            log(f"{e['id']}: ok  (${spent(out):.2f} logged)")
        else:
            failed += 1
            log(f"{e['id']}: FAILED http {code}: {scrub(json.dumps(rec.get('submit') if not rec.get('accepted') else rec.get('status')))[:300]}")
    n_ok = sum(done(out, e["id"]) for e in entries)
    log(f"{n_ok}/{len(entries)} images have an answer; ${spent(out):.2f} logged")
    return 2 if capped else (1 if failed or n_ok < len(entries) else 0)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--view", default="live,side", help="comma list of live,side,front,low,goal (default live,side)")
    p.add_argument("--offsets", default=None, help="'all', 'a:b', or a comma list, in frames relative to ball contact; default: --n spread over --range")
    p.add_argument("--n", type=int, default=20, help="how many instants (each is sent once per view) (default 20)")
    p.add_argument("--range", type=int, nargs=2, default=[-110, 90], metavar=("LO", "HI"))
    p.add_argument("--full", action="store_true", help="send the whole frame plus a rectangle mask over him instead of a padded crop")
    p.add_argument("--zoom", type=float, default=1.0, help="enlarge the padded crop this many times (Lanczos) before sending; 1 = native size; not with --full")
    p.add_argument("--pad", type=float, default=0.35, help="padding around his joint box, each side, as a fraction of its long side")
    p.add_argument("--cap", type=float, default=1.00, help="hard cost cap in dollars (default 1.00)")
    p.add_argument("--est", type=float, default=EST_PER_CALL, help="assumed dollars per call (fal: $0.02 per unit)")
    p.add_argument("--send", choices=["data-uri", "storage"], default="data-uri")
    p.add_argument("--mhr", action="store_true", help="ask for the full MHR parameter set too (default: not needed, smaller answers)")
    p.add_argument("--glb", action="store_true", help="also download the GLB mesh")
    p.add_argument("--out", default=str(C.HERE / "out"))
    p.add_argument("--base-url", default=BASE, help=argparse.SUPPRESS)
    p.add_argument("--poll", type=float, default=1.0, help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None):
    install_scrubbing()
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, a in enumerate(argv[:-1]):     # argparse reads "--offsets -60,-20" as a flag; join it
        if a == "--offsets":
            argv[i:i + 2] = [f"--offsets={argv[i + 1]}"]
            break
    p = parser(); args = p.parse_args(argv)
    if args.zoom < 1:
        p.error("--zoom must be >= 1")
    if args.full and args.zoom != 1:
        p.error("--zoom does not apply to --full (the whole frame is sent as it is)")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
