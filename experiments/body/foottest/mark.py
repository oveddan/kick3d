"""Step 3: vision models mark both ankles and boot tips through the key helper. Crop-and-zoom, 0-1000 grid and JSON answer as in experiments/first_kick/consensus/mark.py. Resumable; stops at the cost cap.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    uv run -q --with numpy --with opencv-python-headless python -B experiments/body/foottest/mark.py pilot|run      # pilot: frames that are NOT in the test"""
import base64, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / "tools/keyhelper")); import client  # noqa: E402
sys.path.insert(0, str(HERE)); import grid  # noqa: E402
MODELS = {"argon": "google/gemini-4-argon", "astra": "openai/gpt-6.3-astra"}; CAP, MARGIN, SIZE = 6.0, .5, 1100; LOCK = threading.Lock()
PROMPT = """This image is a zoomed crop from one frame of a soccer broadcast. It shows Cristiano Ronaldo (Real Madrid, dark teal kit, number 7) around his overhead kick (bicycle kick). This frame is {when}. {seen} Defenders in black-and-white stripes and other players may overlap him; mark only Ronaldo, the player nearest the centre.

Mark these 4 points:
- left_ankle, right_ankle: the centre of the ankle joint, at the level of the ankle bones, not the heel and not the boot.
- left_toe, right_toe: the front tip of the boot. If the boot is motion-blurred, the middle of the blurred tip.

LEFT and RIGHT are HIS OWN left and right, not the sides of the image. Work them out from his body: which way his chest, back and face point, and follow each leg from the hip through the knee to the foot. Seen from behind, his left is on the image's left; seen from the front, his left is on the image's right; when he is upside down or lying, think it through. He strikes the ball with his RIGHT foot.

Coordinates are [x, y] on a 0-1000 grid over the whole image as shown to you: x = 0 is the left edge and x = 1000 the right edge, y = 0 is the top edge and y = 1000 the bottom edge. Be as exact as you can.
Status: "visible" if you can see the point, or "not_visible" if it is hidden behind something, outside the image or cannot be told apart; then use null for xy. Do not guess hidden points.

Reply with strict JSON only, no other text:
{{"points": {{"left_ankle": {{"xy": [x, y], "status": "visible"}}, "right_ankle": {{...}}, "left_toe": {{...}}, "right_toe": {{...}}}}}}"""
SEEN = {"live": "The camera is the main broadcast camera, high beside the pitch.", "high_wide": "The camera is high beside the pitch, closer to the goal.", "behind": "The camera is high behind the goal he is attacking."}


def when(t):
    ms = abs(round(t * 1000)); return f"about {ms} ms {'before' if t < 0 else 'after'} he strikes the ball"


def box(q, ps):
    s = (1.5 if ps == "a" else 1.7) * q["H_px"]; d = 0 if ps == "a" else .08 * s; k = 1 if q["frame"] // 2 % 2 else -1
    return [q["centre"][0] - s / 2 + k * d, q["centre"][1] - s / 2 - k * d, s]


_IM = {}
def frame(n):
    if n not in _IM:
        c = cv2.VideoCapture(str(ROOT / "video/Nt8198a0acA/source.f616.mp4")); c.set(cv2.CAP_PROP_POS_FRAMES, n); ok, im = c.read(); assert ok; _IM[n] = im
    return _IM[n]


def crop(q, ps):
    x, y, s = box(q, ps); M = np.array([[s / SIZE, 0, x + s / SIZE / 2 - .5], [0, s / SIZE, y + s / SIZE / 2 - .5]])
    return cv2.warpAffine(frame(q["frame"]), M, (SIZE, SIZE), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)


def spent():
    f = HERE / "cost.log"; return sum(json.loads(z)["cost"] for z in f.read_text().splitlines()) if f.exists() else 0.


def one(job):
    q, m, ps, d = job; out = d / f"{m}__{q['id']}__{ps}.json"
    if out.exists(): return "kept"
    png = base64.b64encode(cv2.imencode(".png", q["im"][ps])[1].tobytes()).decode(); pr = PROMPT.format(when=when(q["t"]), seen=SEEN[q["shot"]]); err = ""
    for k in range(3):
        if spent() > CAP - MARGIN: return "CAP"
        body = {"model": MODELS[m], "messages": [{"role": "user", "content": [{"type": "text", "text": pr}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}]}]}
        try: st, _, raw = client.request("POST", "https://openrouter.ai/api/v1/chat/completions", {"Content-Type": "application/json"}, json.dumps(body).encode(), timeout=400)
        except OSError as e: err = str(e); time.sleep(10); continue
        if st != 200: err = f"HTTP {st} {raw[:200]!r}"; time.sleep(10 * (k + 1)); continue
        r = json.loads(raw); c = float((r.get("usage") or {}).get("cost") or 0)
        with LOCK: open(HERE / "cost.log", "a").write(json.dumps(dict(job=out.stem, set=d.name, model=MODELS[m], cost=c)) + "\n")
        try:
            txt = r["choices"][0]["message"]["content"]; b = box(q, ps); g = grid.read(txt, b)
            out.write_text(json.dumps(dict(id=q["id"], model=MODELS[m], pass_=ps, box=b, xy=g, answer=txt, cost=c), indent=1)); return "ok"
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as e: err = "unreadable " + repr(e)
    return "FAILED " + err


def main(kind):
    F = json.loads((HERE / "frames.json").read_text())["frames"]
    if kind == "pilot":
        B = json.loads((HERE / "bodies.json").read_text()); ix = json.loads((ROOT / "pipeline/ronaldo/auto/index.json").read_text())["entries"]
        F = [dict(id=e["id"], shot=e["shot"], frame=e["frame"], t=e["t"], H_px=B["player_px"][e["id"]], centre=e["mask_centroid"]) for e in ix if (e["shot"], e["frame"]) in {("live", 427), ("high_wide", 1180), ("behind", 1458)}]
    if not client.available("openrouter"): raise SystemExit("no key helper")
    d = HERE / ("raw" if kind == "run" else "pilot"); d.mkdir(exist_ok=True)
    for q in F: q["im"] = {p: crop(q, p) for p in "ab"}
    if kind == "pilot":
        for q in F: [cv2.imwrite(str(d / f"{q['id']}_{p}.jpg"), q["im"][p]) for p in "ab"]
    J = [(q, m, p, d) for q in F for p in "ab" for m in MODELS]
    with ThreadPoolExecutor(6) as ex:
        for j, r in zip(J, ex.map(one, J)): print(j[0]["id"], j[1], j[2], r, flush=True) if r not in ("ok", "kept") else None
    print(len(list(d.glob("*.json"))), "of", len(J), "answers; spent $%.3f" % spent())


if __name__ == "__main__": main(sys.argv[1])
