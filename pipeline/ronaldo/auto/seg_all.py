"""Ask Roboflow's hosted SAM 3 for every "soccer player" in each planned search region, and keep ALL of them. It does not choose anybody.

    uv run -q python pipeline/ronaldo/auto/seg_all.py --dry-run     # host, number of calls, picture sizes; no key, no network, nothing written
    uv run -q python pipeline/ronaldo/auto/seg_all.py --limit 5     # a first taste: 5 calls
    uv run -q python pipeline/ronaldo/auto/seg_all.py               # the rest: one 1Password prompt, one call per frame not yet cached

Writes seg/<shot>_<frame>.json: {id, shot, frame, region, ok, instances: [{confidence, polygons}]}, polygons in pixels of the region.
Resumable: a frame with ok = true is skipped. seg/calls.log counts every call made, over all runs; --max-calls stops the run there (no price
per call is documented, so the cap is on calls). A refused key or a credit problem stops at once, as do 3 failures in a row.
Key, request and scrubbing are experiments/body/baseline/sam3d/seg_mask.py's own (Bearer header only, read once per process, never printed or saved).

Picture size: SAM 3 enlarges what it gets to 1008 px. A 640 px region puts a 140-200 px player at about 220-315 px for the model and leaves him room to
run and fall; the side close-up, where he is about 400 px, gets 1080. Sent as JPEG quality 95: about 0.1-0.5 MB of base64 per call.
"""
import argparse
import base64
import json
import sys
import time
import urllib.parse

import cv2

import lib as L

sys.path.insert(1, str(L.ROOT.parent / "experiments/body/baseline/sam3d"))
import seg_mask as S  # noqa: E402


def cached(f):
    try:
        return L.load(f).get("ok") is True
    except (OSError, ValueError):
        return False


def main(argv=None):
    if not isinstance(sys.stdout, S._Scrub):
        sys.stdout, sys.stderr = S._Scrub(sys.stdout), S._Scrub(sys.stderr)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", default="soccer player"); p.add_argument("--thresh", type=float, default=0.3, help="SAM 3 score threshold, low on purpose")
    p.add_argument("--shot", default=",".join(L.SHOTS)); p.add_argument("--limit", type=int, help="at most this many calls in this run")
    p.add_argument("--max-calls", type=int, default=260, help="at most this many calls over all runs (seg/calls.log)")
    p.add_argument("--root", default=str(L.HERE), help=argparse.SUPPRESS); p.add_argument("--host", default=S.HOST, help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    a.mode = "concept"
    root = L.Path(a.root); seg = root / "seg"; log = seg / "calls.log"
    plan = [e for e in L.load(root / "plan.json")["frames"] if e["shot"] in a.shot.split(",")]
    todo = [e for e in plan if not cached(seg / f"{e['id']}.json")]
    made = len(log.read_text().splitlines()) if log.exists() else 0
    S.say(f"{len(plan)} planned frames, {len(plan) - len(todo)} cached, {len(todo)} calls to make{f' (this run: at most {a.limit})' if a.limit else ''}; "
          f"{made} made so far, cap {a.max_calls}; prompt: text '{a.prompt}'")
    S.say(f"will contact: {urllib.parse.urlparse(a.host).netloc} (/sam3/concept_segment); 1Password through local `op` once ({S.OP_ACCOUNT}); no other host")
    vid = L.Video()
    jpg = lambda e: cv2.imencode(".jpg", vid.get(e["frame"])[e["region"][1]:e["region"][3], e["region"][0]:e["region"][2]], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()   # noqa: E731
    if a.dry_run:
        for s in a.shot.split(","):
            es = [e for e in todo if e["shot"] == s]
            if es:
                r = es[0]["region"]
                S.say(f"  {s}: {len(es)} calls, {r[2] - r[0]} px square, about {len(jpg(es[len(es) // 2])) * 4 / 3 / 1e6:.2f} MB of base64 each")
        S.say("dry run: nothing sent, no key read, nothing written")
        return 0
    if not todo:
        S.say("nothing to do"); return 0
    seg.mkdir(parents=True, exist_ok=True)
    in_row, n, capped = 0, 0, False
    for e in todo:
        if a.limit and n >= a.limit:
            S.say(f"--limit {a.limit} reached"); capped = True; break
        ok, st, d, t0 = False, 0, {}, time.time()
        for attempt in range(2):
            if made >= a.max_calls:
                capped = True; break
            # log before sending: a call that times out may still have been served
            made += 1; n += attempt == 0
            with open(log, "a") as f:
                f.write(json.dumps({"id": e["id"], "attempt": attempt, "t": round(time.time())}) + "\n")
            body = {"image": {"type": "base64", "value": base64.b64encode(jpg(e)).decode()}, "model_id": "sam3/sam3_final",
                    "prompts": [{"type": "text", "text": a.prompt}], "output_prob_thresh": a.thresh, "format": "polygon"}
            st, d = S.post(a.host, "/sam3/concept_segment", body)
            if st < 500 and st != 429:
                break
            time.sleep(1)
        if capped and st == 0:
            S.say(f"cap of {a.max_calls} calls reached: stopping before {e['id']}"); break
        inst = S.instances(d) if st < 300 else []
        ok = st < 300 and "prompt_results" in d
        rec = {"id": e["id"], "shot": e["shot"], "frame": e["frame"], "region": e["region"], "prompt": a.prompt, "thresh": a.thresh, "ok": ok, "http": st,
               "instances": [{"confidence": round(c, 4), "polygons": q} for c, q in inst]}
        if not ok:
            rec["answer"] = d
        (seg / f"{e['id']}.json").write_text(S.scrub(json.dumps(rec)))
        if ok:
            in_row = 0; S.say(f"{e['id']}: {len(inst)} instances  ({time.time() - t0:.1f}s)")
        else:
            in_row += 1; S.say(f"{e['id']}: FAILED http {st}: {S.scrub(json.dumps(d))[:300]}")
            if st in (401, 402, 403) or in_row >= 3:
                S.say("stopping: " + {401: "the key was refused", 403: "the key was refused", 402: "payment or credits needed"}.get(st, "3 failures in a row")); break
    left = [e["id"] for e in plan if not cached(seg / f"{e['id']}.json")]
    S.say(f"{len(plan) - len(left)}/{len(plan)} frames cached; {made} calls made over all runs")
    return 0 if not left else 2 if capped else 1


if __name__ == "__main__":
    sys.exit(main())
