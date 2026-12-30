"""Make the 'this is him' mask for each crop with a SEGMENTATION MODEL (Roboflow's hosted SAM 3) instead of from our own 3D body.

  uv run -q python experiments/body/baseline/sam3d/run_sam3d.py --view live --offsets=-5,0,6,16 --out experiments/body/baseline/sam3d/out_segmask --dry-run   # crops + index.json
  uv run -q python experiments/body/baseline/sam3d/seg_mask.py experiments/body/baseline/sam3d/out_segmask --dry-run    # what it would do; no key, no network, nothing written
  uv run -q python experiments/body/baseline/sam3d/seg_mask.py experiments/body/baseline/sam3d/out_segmask              # THE RUN: one 1Password prompt, one request per crop

Writes crops/<id>_mask.png (white = him, exactly the crop's pixel size; run_sam3d.py sends it as mask_url), segmask_preview.jpg
(crop | mask overlay, one row per crop) and segmask_report.json (per crop: prompt point, instances found, which one was chosen, why).

WHAT THE PROMPT IS (nothing else about our 3D body is used):
  1. a text concept, default "soccer player" (--prompt): SAM 3 returns EVERY matching person as its own instance, so the white and the dark kit
     come back as separate masks even where they overlap;
  2. ONE point per crop, the projected midpoint of our two hips, standing in for the player position a tracker would give. The instance
     whose mask contains that point is him (highest confidence if several do). If none contains it, the nearest instance within 12% of the
     crop side; otherwise NO mask is written for that crop and the run exits 1 (run_sam3d.py would then send that crop unmasked).
  --mode point instead sends only that one positive point to SAM 3's interactive endpoint (visual_segment) and takes the best mask.
No joint, limb, head or box from our body reaches the model or the choice. The hip point is the single thing taken from our reconstruction.

API (from the local install pipeline/workflow/.venv/lib/python3.12/site-packages, see the README section "Segmentation mask"):
  POST {host}/sam3/concept_segment?api_key=<key>   Authorization: Bearer <key>     (inference_sdk/http/client.py sam3_concept_segment, _post_images,
       __wrap_url_with_api_key; transport "both" + select_api_v0 for hosted: roboflow_workflows/.../segment_anything3/v3.py _run_remote_batch)
       body {"image":{"type":"base64","value":<jpeg b64>}, "model_id":"sam3/sam3_final", "prompts":[{"type":"text","text":...}],
             "output_prob_thresh":0.3, "format":"polygon"}      (inference/core/entities/requests/sam3.py, segment_anything_common/prompts.py)
       answer {"prompt_results":[{"prompt_index":0,"predictions":[{"masks":[[[x,y],...],...],"confidence":0.9,"format":"polygon"}]}]}
  POST {host}/sam3/visual_segment  (--mode point)  body {"image":..., "prompts":{"prompts":[{"points":[{"x":..,"y":..,"positive":true}]}]},
       "multimask_output":true, "format":"json"}; answer {"predictions":[{"masks":[polygon,...],"confidence":..}]}
  host: https://infer.roboflow.com (HOSTED_CORE_MODEL_URL in roboflow_workflows/configuration.py:129 and inference/core/env.py:1058). Printed at start.

Key (same approach as training/dataset/upload_roboflow.py): read ONCE per process, only when the first request is about to be made, from the 1Password item
named by KICK3D_OP_ROBOFLOW_ITEM and KICK3D_OP_ROBOFLOW_ACCOUNT, via `op item get ... --format json` (the CONCEALED field). Held in a module variable;
never printed, written, or put in the environment or a command line. It does go on the wire in the URL query and the Authorization header
(the library's own "both" transport, which the hosted route is documented to use); every byte printed or written is scrubbed of it, and so are error texts.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OP = "/opt/homebrew/bin/op"
OP_ITEM = os.environ.get("KICK3D_OP_ROBOFLOW_ITEM", "")
OP_ACCOUNT = os.environ.get("KICK3D_OP_ROBOFLOW_ACCOUNT", "")
HOST = "https://serverless.roboflow.com"   # per docs.roboflow.com/models/supported-models/sam3 (read 2026-12-21); key as Bearer header only
_KEY = None
KEY_READS = 0


# ---------------------------------------------------------------- key and scrubbing
def read_key() -> str:
    global _KEY, KEY_READS
    if _KEY is not None:
        return _KEY
    unset = [name for name in ("KICK3D_OP_ROBOFLOW_ITEM", "KICK3D_OP_ROBOFLOW_ACCOUNT") if not os.environ.get(name)]
    if unset:
        raise SystemExit(f"set {' and '.join(unset)} to name the 1Password item that holds the key (see tools/keyhelper/README.md)")
    KEY_READS += 1
    r = subprocess.run([OP, "item", "get", OP_ITEM, "--account", OP_ACCOUNT, "--format", "json"],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise SystemExit(f"op could not read '{OP_ITEM}' from {OP_ACCOUNT}: {r.stderr.strip()}")
    key = None
    for f in json.loads(r.stdout).get("fields", []):
        if str(f.get("type", "")).upper() == "CONCEALED" and f.get("value"):
            key = f["value"]
            break
    if not key:
        raise SystemExit(f"1Password item '{OP_ITEM}' has no CONCEALED field with a value")
    _KEY = key
    return key


def helper():
    """tools/keyhelper/client.py when KICK3D_KEYHELPER is set and a helper there holds the roboflow key, else None (then the key comes from `op`, as before)."""
    if not os.environ.get("KICK3D_KEYHELPER"):
        return None
    d = str(Path(__file__).resolve().parents[4] / "tools" / "keyhelper")
    if d not in sys.path:
        sys.path.append(d)
    import client
    return client if client.available("roboflow") else None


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


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- Roboflow
def post(host, path, body, timeout=120):
    """-> (http status, parsed json). Key in the query string and as a Bearer header, as the library's hosted route does."""
    K = helper()
    url = f"{host.rstrip('/')}{path}"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if not K:
        headers["Authorization"] = f"Bearer {read_key()}"
    rq = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers=headers)
    try:
        if K:                          # the helper adds the key
            st, _, raw = K.request("POST", url, headers, rq.data, timeout)
            if st < 300:
                return st, json.loads(raw or b"{}")
            txt = scrub(raw.decode("utf8", "replace"))
            try: return st, json.loads(txt)
            except ValueError: return st, {"error_text": txt[:1000]}
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as ex:
        txt = scrub(ex.read().decode("utf8", "replace"))
        try: return ex.code, json.loads(txt)
        except ValueError: return ex.code, {"error_text": txt[:1000]}
    except Exception as ex:   # noqa: BLE001  (urllib error texts can contain the URL, which holds the key)
        return 599, {"error_text": scrub(f"{type(ex).__name__}: {ex}")[:500]}


def call(args, jpg_bytes, point):
    img = {"type": "base64", "value": base64.b64encode(jpg_bytes).decode()}
    if args.mode == "concept":
        path = "/sam3/concept_segment"
        body = {"image": img, "model_id": "sam3/sam3_final", "prompts": [{"type": "text", "text": args.prompt}],
                "output_prob_thresh": args.thresh, "format": "polygon"}
    else:
        path = "/sam3/visual_segment"
        body = {"image": img, "prompts": {"prompts": [{"points": [{"x": float(point[0]), "y": float(point[1]), "positive": True}]}]},
                "multimask_output": True, "format": "json"}
    for attempt in range(2):
        st, d = post(args.host, path, body)
        if st < 500 and st != 429:
            break
    return st, d


def instances(d):
    """Answer -> [(confidence, [polygon, ...])]; polygon = list of [x, y]. Handles the SAM 3 concept answer and the visual_segment answer."""
    out = []
    preds = [p for pr in d.get("prompt_results", []) for p in pr.get("predictions", [])] + list(d.get("predictions", []))
    for p in preds:
        polys = [m for m in (p.get("masks") or []) if isinstance(m, list) and len(m) >= 3]
        if polys:
            out.append((float(p.get("confidence", 0.0)), polys))
    return out


def raster(polys, W, H):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(p, float)).astype(np.int32) for p in polys], 255)
    return m


def choose(masks, confs, pt, W, H):
    """Pick him. Contains the point (highest confidence) > nearest within 12% of the crop side > None."""
    x, y = int(round(min(max(pt[0], 0), W - 1))), int(round(min(max(pt[1], 0), H - 1)))
    inside = [i for i, m in enumerate(masks) if m[y, x] > 0]
    if inside:
        return max(inside, key=lambda i: confs[i]), "contains the point"
    best, bd = None, 0.12 * max(W, H)
    for i, m in enumerate(masks):
        d = cv2.distanceTransform(255 - m, cv2.DIST_L2, 3)[y, x] if m.any() else 1e9
        if d < bd:
            best, bd = i, d
    return (best, f"nearest, {bd:.0f}px from the point") if best is not None else (None, "no instance contains or is near the point")


# ---------------------------------------------------------------- the run
def prompt_point(e, ref, views):
    """The ONE thing taken from our reconstruction: projected hip midpoint, in pixels of the crop as sent."""
    z = float(e.get("zoom", 1) or 1); x0, y0 = e["crop"][:2]
    p = C.project(views[e["view"]][str(e["offset"])]["camera"], C.hip_mid(ref[e["offset"]]))
    return None if p is None else (np.array(p) - [x0, y0]) * z


def sheet(rows, dest, h=380):
    tiles = []
    for name, crop, mask, note in rows:
        s = h / crop.shape[0]; c = cv2.resize(crop, None, fx=s, fy=s); ov = c.copy()
        if mask is not None:
            mm = cv2.resize(mask, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            ov[mm] = (0.45 * ov[mm] + 0.55 * np.array([60, 230, 60])).astype(np.uint8)
            cv2.drawContours(ov, cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 0), 2)
        for im, t in ((c, name), (ov, note)):
            cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(np.hstack([c, ov]))
    W = max(t.shape[1] for t in tiles)
    cv2.imwrite(str(dest), np.vstack([cv2.copyMakeBorder(t, 0, 0, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def run(args):
    out = Path(args.out); idx = json.loads((out / "index.json").read_text()); entries = idx["entries"]
    ref, views = C.load_reference(), C.load_views()
    todo = []
    for e in entries:
        f = out / "crops" / f"{e['id']}.jpg"
        if not f.exists():
            raise SystemExit(f"{f} missing: run run_sam3d.py --dry-run --out {out} first")
        pt = prompt_point(e, ref, views)
        if pt is None:
            say(f"{e['id']}: hip midpoint is behind the camera, skipped"); continue
        todo.append((e, f, pt))
    what = f"text '{args.prompt}' + choose by hip point" if args.mode == "concept" else "one positive hip point (interactive endpoint)"
    say(f"{len(todo)} crops in {out}; prompt: {what}")
    say(f"will contact: {urllib.parse.urlparse(args.host).netloc} (Roboflow hosted SAM 3, {'/sam3/concept_segment' if args.mode == 'concept' else '/sam3/visual_segment'}); "
        f"1Password via local `op` once ({OP_ACCOUNT}); no other host")
    if args.dry_run:
        for e, f, pt in todo:
            say(f"  {e['id']}: prompt point ({pt[0]:.0f}, {pt[1]:.0f}) of {e['sent'][0]}x{e['sent'][1]}")
        say("dry run: nothing sent, no key read, nothing written")
        return 0
    rep_f = out / "segmask_report.json"
    report = json.loads(rep_f.read_text()) if rep_f.exists() else {}
    rows, failed = [], 0
    for e, f, pt in todo:
        i = e["id"]; mf = out / "crops" / f"{i}_mask.png"
        crop = cv2.imread(str(f)); H, W = crop.shape[:2]
        if report.get(i, {}).get("ok") and mf.exists() and not args.force:
            say(f"{i}: already done (use --force to redo)")
            rows.append((i, crop, cv2.imread(str(mf), 0), "kept")); continue
        st, d = call(args, f.read_bytes(), pt)
        if st in (401, 403):
            say(f"{i}: HTTP {st}, the key was refused; stopping"); failed += 1; break
        if st == 402:
            say(f"{i}: HTTP 402, Roboflow says payment/credits are needed; stopping"); failed += 1; break
        if st >= 300:
            say(f"{i}: FAILED http {st}: {scrub(json.dumps(d))[:300]}"); failed += 1
            report[i] = {"ok": False, "http": st}; continue
        inst = instances(d)
        masks = [raster(p, W, H) for _, p in inst]; confs = [c for c, _ in inst]
        k, why = choose(masks, confs, pt, W, H)
        info = {"ok": k is not None, "http": st, "point": [round(float(pt[0]), 1), round(float(pt[1]), 1)], "instances": len(inst),
                "confidences": [round(c, 3) for c in confs], "chosen": k, "why": why}
        if k is None:
            failed += 1; info["ok"] = False
            if mf.exists() and report.get(i, {}).get("seg"): mf.unlink()
            say(f"{i}: {len(inst)} instances, none is him ({why}); NO mask written")
            rows.append((i, crop, None, "no mask")); report[i] = info; continue
        m = masks[k]; cv2.imwrite(str(mf), m)
        info.update(seg=True, white_pct=round(float((m > 0).mean() * 100), 1))
        report[i] = info
        say(f"{i}: {len(inst)} instances, chose #{k} (conf {confs[k]:.2f}, {why}), {info['white_pct']}% white")
        rows.append((i, crop, m, f"conf {confs[k]:.2f} of {len(inst)}"))
    rep_f.write_text(json.dumps(report, indent=1))
    if rows:
        sheet(rows, out / "segmask_preview.jpg")
        say(f"preview sheet: {out / 'segmask_preview.jpg'}")
    n_ok = sum(1 for e, _, _ in todo if report.get(e["id"], {}).get("ok"))
    say(f"{n_ok}/{len(todo)} masks written")
    return 1 if failed or n_ok < len(todo) else 0


def main(argv=None):
    sys.stdout, sys.stderr = _Scrub(sys.stdout), _Scrub(sys.stderr)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="an out folder that has had run_sam3d.py --dry-run (crops/ and index.json)")
    p.add_argument("--mode", choices=["concept", "point"], default="concept")
    p.add_argument("--prompt", default="soccer player", help="text concept for --mode concept (short noun phrase)")
    p.add_argument("--thresh", type=float, default=0.3, help="SAM 3 score threshold; low on purpose, we choose by the point")
    p.add_argument("--force", action="store_true", help="redo crops that already have a mask from this script")
    p.add_argument("--host", default=HOST, help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
