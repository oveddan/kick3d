"""Question 3. Two ways to a camera at the pass, using only the chain's own code:
(a) follow the background back from the stored shot-on-goal camera, put back on the painted lines every 0.25 s (pipeline/live/sequence.py, class Shot);
(b) solve the pass picture afresh (pipeline/live/cam, learned solver, then classical).
Writes out/cams.pkl {shot: {frame: camera}} and out/cameras.json."""
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

from shared import OUT, cameras, events, video, np
from clip import SERIE_A

import nets
import ptz_track as track
import sequence
import solve as cam

PASS = SERIE_A.clock_zero_frame      # last picture before the pass, by eye (the ball is not at rest: dribbled at 2 to 4 m/s)
AHEAD = 12

if __name__ == "__main__":
    v, ev, stored = video(), events(), cameras()
    shots = [e for e in ev if e["step"] == "cuts" and not e["partial"]][0]["shots"]
    J = [[np.nan] * 3 if p is None else p for p in [e for e in ev if e["step"] == "body3d"][0]["joints"]]
    J = np.array(J, float)
    out, kept = {}, {}
    with ProcessPoolExecutor(5, initializer=cam.warm) as pool, ThreadPoolExecutor(1) as net:
        for s, f in PASS.items():
            t = time.time()
            c = stored[s]
            view = dict(shot=s, frame=c["frame"], range=shots[s][:2], camera=c["camera"], score=c["score"])
            one = sequence.Shot(v, view, J, 50.0, pool, None, 12)
            one.look(max(f - 80 - c["frame"], one.lo), AHEAD, set())
            cams, seen = one.settled()
            kept[s] = {c["frame"] + k: track.to_json(x) for k, x in cams.items()}
            im = v.grab([f])[f]
            row = dict(followed_back_to=c["frame"] + min(cams), stops={str(k): x for k, x in one.stops.items()}, anchors={c["frame"] + k: a for k, a in sorted(seen.items())})
            if f in kept[s]:
                row["at_pass"] = {k: x for k, x in pool.submit(track.anchor, im, kept[s][f]).result().items()}
            rec = net.submit(nets.look, im).result()
            fresh = pool.submit(cam.solve, "learned", im, rec, str(OUT / f"fresh_{s}.jpg")).result()
            row["fresh_learned"] = {k: fresh[k] for k in ("accepted", "why", "score", "camera", "found")}
            if not fresh["accepted"]:
                old = pool.submit(cam.solve, "classical", im, None, str(OUT / f"fresh_{s}.jpg")).result()
                row["fresh_classical"] = {k: old[k] for k in ("accepted", "why", "score", "camera")}
            if f in kept[s]:
                cam.sketch(im, kept[s][f], str(OUT / f"followed_{s}.jpg"))
            row["seconds"] = round(time.time() - t, 1)
            out[s] = row
            (OUT / "cameras.json").write_text(json.dumps(out, indent=1))
            pickle.dump(kept, open(OUT / "cams.pkl", "wb"))
            print(s, json.dumps({k: x for k, x in row.items() if k != "anchors"})[:1800], flush=True)
            print("   anchors", [(k, a["accepted"], a["markings"], a["line_px"], a["pull_px"]) for k, a in row["anchors"].items()], flush=True)
