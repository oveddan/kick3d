"""How many pictures one hosted request can carry.   ... probe.py CLIP N [N ...]   Appends to out/probe.jsonl."""
import json
import sys
import time

import feed
import hosted

if "-q" in sys.argv:            # smaller files, to find the time limit apart from the size limit
    i = sys.argv.index("-q")
    feed.QUALITY = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
g = feed.given(sys.argv[1])
V = feed.views(g, False)
want = feed.looked(g, V)
at = {v["shot"]: v["contact"] for v in V}
want += [(s, k) for s in at for k in (7, 8, 10, 11, 13, 14) if (s, k) not in want]
jpg = feed.pictures(g, [at[s] + k for s, k in want])
box = {s: feed.boxes(sys.argv[1], s, [at[s] + k for q, k in want if q == s]) for s in at}
for n in map(int, sys.argv[2:]):
    some, t = (want * 5)[:n], time.time()
    row = dict(clip=sys.argv[1], pictures=n, jpeg_quality=feed.QUALITY, megabytes=round(sum(len(jpg[at[s] + k]) for s, k in some) / 1e6, 1))
    try:
        out, seconds = hosted.run("motion/kick3d-motion-joints", {"image": [hosted.image(jpg[at[s] + k]) for s, k in some], "kicker_box": [box[s][at[s] + k] for s, k in some]}, timeout=600, tries=1)
        row.update(ok=True, seconds=round(seconds, 1), people=[len(o["people"]) for o in out][:200].count(0))
    except Exception as error:  # noqa: BLE001
        row.update(ok=False, seconds=round(time.time() - t, 1), error=str(error)[:600])
    print(row, flush=True)
    with open(feed.OUT / "probe.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    if "402" in row.get("error", ""):
        break
