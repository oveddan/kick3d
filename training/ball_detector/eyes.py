"""Sheet of the best picks (0.3 and up) on pictures where the ball's true place is not known, to be judged by eye into eye.json.   pipeline/workflow/.venv/bin/python -B training/ball_detector/eyes.py TAG [TAG ...]"""
import sys
import score, sheet
T = []
for tag in sys.argv[1:]:
    for c in (["seriea", "yfb", "pulisic", "yamal"] if tag.startswith("f1") else ["pfof", "rnvd", "ronaldo", "yamal"] if tag.startswith("f2") else ["yamal"]):
        for r in score.pictures(c):
            p = score.ANS / tag / (r["id"] + ".json")
            if r["boxes"] and r["boxes"][0][0] is None and p.exists():
                b = [d for d in score.load(p)["balls"] if d["conf"] >= .3][:1]
                if b: q = b[0]["box"]; e = max(130, 5 * max(q[2] - q[0], q[3] - q[1])); T.append(("%s|%s" % (tag, r["id"]), [(q[0] + q[2] - e) / 2, (q[1] + q[3] - e) / 2, e], [(q, (0, 165, 255), "%.2f" % b[0]["conf"])]))
print(len(T), [t[0] for t in T]); sheet.tiles([(t[0].split("|")[1], *t[1:]) for t in T], "eyes.jpg", 8, 230)
