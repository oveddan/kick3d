"""Makes the two lists of 2026-12-24, once: blind_list.json (/?q=blind) and sides2_list.json (/?q=sides2). Reads the answers, changes none.

    python3 -B training/labels/flight_lists.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]      # select.py would hide Python's own "select"
import json  # noqa: E402
import random  # noqa: E402

SEED = 20261224
J = lambda p: json.loads(Path(p).read_text())
PIC = {p["id"]: p for p in J(HERE / "pictures.json")["pictures"]}
ANS = {f.stem: J(f) for f in sorted((HERE / "corrections").glob("*.json"))}


def put(name, note, rows):
    f = HERE / name
    if f.exists():
        raise SystemExit(name + " exists; delete it first to choose again")
    f.write_text(json.dumps(dict(note=note, pictures=rows), indent=1) + "\n")
    print(name, len(rows))


def blind():
    """One picture of every shot, then another of every shot, ...: never two of a shot in a row."""
    rng, shots = random.Random(SEED), {}
    for i, c in ANS.items():
        if PIC[i]["clip"] == "yamal" and c["status"] == "done":
            shots.setdefault(PIC[i]["shot"], []).append(i)
    for v in shots.values():
        rng.shuffle(v)
    out = []
    while any(shots.values()):
        turn = [s for s in shots if shots[s]]
        rng.shuffle(turn)
        while out and PIC[out[-1]]["shot"] == turn[0] and len(turn) > 1:
            rng.shuffle(turn)
        out += [shots[s].pop() for s in turn]
    assert all(PIC[a]["shot"] != PIC[b]["shot"] for a, b in zip(out, out[1:])), "two of a shot in a row: change SEED"
    put("blind_list.json", "Lamine Yamal pictures he has corrected, to mark again from nothing. Shots mixed.", [dict(id=i, shot=PIC[i]["shot"]) for i in out])


def sides2():
    again = {p["id"] for p in J(HERE / "track_check/look_again.json")["pictures"]}
    leg = lambda c: any(c["joints"].get(s + "_ankle", {}).get("how") == "swap" for s in ("left", "right"))
    swapped = {}
    for i, c in ANS.items():
        if leg(c) and c["status"] != "dropped":
            swapped[PIC[i]["shot"]] = swapped.get(PIC[i]["shot"], 0) + 1
    rows = []
    for i, p in PIC.items():
        c = ANS.get(i)
        if p["clip"] == "yfb" and p["split"] == "train" and not (c and (c["status"] != "open" or c.get("sides"))):
            n = swapped.get(p["shot"], 0)
            rows.append(((i not in again, -n, p["shot"], p["frame"]), dict(id=i, shot=p["shot"], why="look again" if i in again else "%d leg swaps in this shot" % n if n else "not answered")))
    put("sides2_list.json", "Bellingham training pictures without an answer. Look-again pictures first, then shots where he swapped legs.", [r for _, r in sorted(rows, key=lambda r: r[0])])


blind()
sides2()
