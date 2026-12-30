"""Hosted v2's kept answers: do its toes and neck sit on the joints a stock start would have copied them from? No network.
    .venv/bin/python -B hosted_twins.py   -> work/hosted_twins.json"""
from common import *
PAIRS = (("neck", "nose"), ("left_toe", "left_eye"), ("right_toe", "right_eye"))


def gaps(answers, pics):
    G = [(pick(a, p["box"]), p["H"]) for a, p in zip(answers, pics)]; out = {}
    for t, s in PAIRS:
        d = [np.linalg.norm(g[1][t] - g[1][s]) / H * 100 for g, H in G if g and t in g[1] and s in g[1]]; out[f"{t} to {s}"] = dict(n=len(d), median=round(float(np.median(d)), 1), smallest=round(float(min(d)), 1), under_2=int(sum(x < 2 for x in d))) if d else dict(n=0)
    return out


def main():
    F = front(); T = {p["path"].stem: p for p in pictures(V2 / "work/data/train", V2N)}; ans = V2 / "work/answers/new/front"; diag = sorted((ROOT / "training/pose_finetunes/diag/work/answers/v2").glob("*.json"))
    out = dict(hosted_v2_front=gaps([load(ans / (p["path"].stem + ".json")) for p in F], F), hosted_v2_own_training_pictures=gaps([load(f) for f in diag], [T[f.stem] for f in diag]))
    dump(W / "hosted_twins.json", out); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()
