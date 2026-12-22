"""Approach c: keep only the paint pixels inside SAM 3's "white pitch line" outlines (confidence over 0.5, chosen in advance), then the classical search."""
import json, time
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
from shots import CONTACT, HERE, frame, hand
import assign as A
from lines import detect
from run_all import pack


def one(k):
    n = CONTACT[k]; im = frame(k[0], n); t = time.time(); m = np.zeros(im.shape[:2], np.uint8)
    for p in json.loads((HERE / f"work/sam/{k[0]}_{n}.json").read_text())["prompt_results"][0]["predictions"]:
        if p["confidence"] > .5: cv2.fillPoly(m, [np.int32(q) for q in p["masks"]], 1)
    m = cv2.dilate(m, np.ones((9, 9))) > 0; _, th = detect(im); ls, th = detect(im, th & m); ev = A.Evidence(im, ls, th)
    A.ERRORS.clear(); err = {}
    try: r, _ = A.classical(im, ev)
    except Exception as x: print(k, repr(x)); r = None; err["sam_error"] = repr(x)
    return dict(clip=k[0], shot=k[1], sam=pack(r, hand(*k)[0], time.time() - t), errors=dict(A.ERRORS), **err)


if __name__ == "__main__":
    R = []
    with ProcessPoolExecutor(6) as p:
        for r in p.map(one, CONTACT): R.append(r); s = r["sam"]; print(r["clip"], r["shot"], s["accepted"], s.get("vs_hand"), s["check"].get("why"), s["check"].get("sd_rel"), flush=True)
    (HERE / "work/sam.json").write_text(json.dumps(R))
