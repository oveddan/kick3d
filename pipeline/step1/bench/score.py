"""Score predicted transitions against labelled ones. Standard library only.

    python3 pipeline/step1/bench/score.py                      # labels: pipeline/step1/testset/*.json
    python3 pipeline/step1/bench/score.py --labels pipeline/step1/bench/reference --name provisional

A prediction matches a label if its [first, last] overlaps the labelled [first, last] widened by the tolerance
(default 2 frames at 25 fps, scaled by the video's fps). Matching is one to one. Videos without labels or without
predictions are left out. Writes <name>.md and <name>.json (default name: results).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
from common import BENCH, ROOT, video_id  # noqa: E402


def tolerance_frames(fps, at_25=2.0):
    return int(at_25 * fps / 25.0 + 0.5)


def mid(t):
    return (t["first"] + t["last"]) / 2


def match(labels, preds, tol, required=None):
    """Largest one-to-one matching, nearer predictions tried first. Returns {label index: prediction index}.
    The first `required` labels (default: all) get the largest matching of their own; the rest share what is left."""
    cand = [sorted((j for j, p in enumerate(preds) if p["last"] >= g["first"] - tol and p["first"] <= g["last"] + tol),
                   key=lambda j: abs(mid(preds[j]) - mid(g))) for g in labels]
    owner = {}  # prediction -> label

    def assign(i, seen):
        for j in cand[i]:
            if j not in seen and j not in owner:
                owner[j] = i
                return True
        for j in cand[i]:
            if j not in seen:
                seen.add(j)
                if assign(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    n = len(labels) if required is None else required
    # required labels first: a later augmenting path can move them to another prediction but never unmatches them
    for i in sorted(range(len(labels)), key=lambda i: (i >= n, len(cand[i]), labels[i]["first"])):
        assign(i, set())
    return {i: j for j, i in owner.items()}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def score_video(labels, preds, fps, tol_at_25=2.0, ignore=()):
    """Labels of an ignored type are optional: not a miss, and a prediction matched to one is not a false alarm."""
    tol = tolerance_frames(fps, tol_at_25)
    wanted = [g for g in labels if g["type"] not in ignore]
    optional = [g for g in labels if g["type"] in ignore]
    both = match(wanted + optional, preds, tol, required=len(wanted))  # together, so an optional match can move over
    m = {i: j for i, j in both.items() if i < len(wanted)}
    false = [p for j, p in enumerate(preds) if j not in set(both.values())]
    types = {}
    for i, g in enumerate(wanted):
        t = types.setdefault(g["type"], {"labelled": 0, "found": 0})
        t["labelled"] += 1
        t["found"] += i in m
    errors = [abs(mid(preds[j]) - wanted[i]["first"]) for i, j in m.items() if wanted[i]["type"] == "cut"]
    return {**prf(len(m), len(false), len(wanted) - len(m)), "tolerance_frames": tol, "per_type": types,
            "cut_boundary_errors": errors,
            "misses": [{k: g[k] for k in ("type", "first", "last")} for i, g in enumerate(wanted) if i not in m],
            "false_alarms": [{k: p.get(k) for k in ("type", "first", "last", "score")} for p in false]}


def total(rows):
    """Pool several score_video results."""
    out = prf(*(sum(r[k] for r in rows) for k in ("tp", "fp", "fn")))
    types = {}
    for r in rows:
        for name, t in r["per_type"].items():
            a = types.setdefault(name, {"labelled": 0, "found": 0})
            a["labelled"] += t["labelled"]
            a["found"] += t["found"]
    errors = [e for r in rows for e in r["cut_boundary_errors"]]
    return {**out, "per_type": types, "cut_boundary_errors": errors}


def load_labels(folder):
    """{video_id: (file data, fps or None)}. Unreadable or half-written files are skipped with a warning."""
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        try:
            d = json.loads(f.read_text())
            trans = d["transitions"]
            assert all({"type", "first", "last"} <= set(t) for t in trans)
        except (ValueError, KeyError, TypeError, AssertionError, OSError) as e:
            print(f"skipping {f}: {type(e).__name__} {e}", file=sys.stderr)
            continue
        out[video_id(d["video"]) if d.get("video") else f.stem] = d
    return out


def fmt(x, places=3):
    return "-" if x is None else f"{x:.{places}f}"


def span(t):
    a, b = t["first"], t["last"]
    return f"{a}" if a == b else f"{a}-{b}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def mean_error(r):
    e = r["cut_boundary_errors"]
    return fmt(sum(e) / len(e), 2) if e else "-"


def report(results, runtimes, header):
    lines = list(header)
    dets = list(results)
    cols = ["detector", "video", "precision", "recall", "F1", "TP", "FP", "FN", "cut error (frames)", "seconds"]
    rows = []
    for d in dets:
        for vid, r in list(results[d]["videos"].items()) + [("ALL", results[d]["all"])]:
            secs = runtimes.get(vid, {}).get("runs", {}).get(d, {}).get("seconds")
            rows.append([d, vid, fmt(r["precision"]), fmt(r["recall"]), fmt(r["f1"]), str(r["tp"]), str(r["fp"]),
                         str(r["fn"]), mean_error(r), fmt(secs, 1)])
    lines += ["## Summary", ""] + table(cols, rows)
    types = sorted({t for d in dets for t in results[d]["all"]["per_type"]})
    rows = []
    for d in dets:
        cells = []
        for t in types:
            a = results[d]["all"]["per_type"].get(t, {"labelled": 0, "found": 0})
            cells.append(f"{a['found']}/{a['labelled']} ({fmt(a['found'] / a['labelled'] if a['labelled'] else None, 2)})")
        rows.append([d] + cells)
    lines += ["", "## Recall by labelled type (found/labelled)", "",
              "False alarms have no labelled type, so precision and F1 exist only overall.", ""]
    lines += table(["detector"] + types, rows)
    lines += ["", "## Misses and false alarms (frame numbers)"]
    for d in dets:
        lines += ["", f"### {d}", ""]
        for vid, r in results[d]["videos"].items():
            miss = ", ".join(f"{span(g)} ({g['type']})" for g in r["misses"]) or "none"
            false = ", ".join(span(p) + (f" ({p['type']})" if p["type"] else "") for p in r["false_alarms"]) or "none"
            lines += [f"- {vid} (tolerance {r['tolerance_frames']})", f"  - missed: {miss}", f"  - false: {false}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=ROOT / "step1" / "testset")
    ap.add_argument("--pred", type=Path, default=BENCH / "pred")
    ap.add_argument("--name", default="results")
    ap.add_argument("--tolerance", type=float, default=2.0, help="frames at 25 fps")
    ap.add_argument("--ignore-types", nargs="*", default=[], help="e.g. flash other: neither required nor penalised")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    labels = load_labels(args.labels)
    if not labels:
        sys.exit(f"no readable labels in {args.labels}")
    rt_path = args.pred / "runtimes.json"
    runtimes = json.loads(rt_path.read_text()) if rt_path.exists() else {}
    results = {}
    for det_dir in sorted(p for p in args.pred.iterdir() if p.is_dir()):
        vids = {}
        for vid, d in labels.items():
            f = det_dir / f"{vid}.json"
            if not f.exists():
                continue
            fps = d.get("fps") or runtimes.get(vid, {}).get("fps")
            if not fps:
                sys.exit(f"no fps for {vid}")
            vids[vid] = score_video(d["transitions"], json.loads(f.read_text()), float(fps), args.tolerance,
                                    args.ignore_types)
        if vids:
            results[det_dir.name] = {"videos": vids, "all": total(list(vids.values()))}
    if not results:
        sys.exit("no predictions for any labelled video")
    scored = sorted({v for r in results.values() for v in r["videos"]})
    missing = sorted(set(labels) - set(scored))
    partial = {d: sorted(set(scored) - set(r["videos"])) for d, r in results.items() if set(scored) - set(r["videos"])}
    unlabelled = sorted(set(runtimes) - set(labels))
    header = ["# Cut detector benchmark", ""]
    if args.note:
        header += [f"**{args.note}**", ""]
    header += [f"Labels: `{args.labels.resolve().relative_to(ROOT) if args.labels.resolve().is_relative_to(ROOT) else args.labels}`. "
               f"Tolerance {args.tolerance:g} frames at 25 fps, scaled by fps. Ignored types: {args.ignore_types or 'none'}.",
               f"Scored videos: {', '.join(scored)}."]
    if unlabelled:
        header.append(f"Predicted but not labelled (not scored): {', '.join(unlabelled)}.")
    if missing:
        header.append(f"Labelled but without predictions: {', '.join(missing)}.")
    if partial:
        header.append(f"WARNING, pooled rows are not comparable: detectors missing some videos: {partial}.")
    if "transnetv2" in results:
        header.append("Detectors run with their default settings, plus one rule of ours for `transnetv2`: a run of 2 or fewer frames "
                      "above the threshold counts as a hard cut at the frame after the run.")
    header.append("")
    md = report(results, runtimes, header)
    (BENCH / f"{args.name}.md").write_text(md)
    (BENCH / f"{args.name}.json").write_text(json.dumps(
        {"labels": str(args.labels), "tolerance_at_25fps": args.tolerance, "ignore_types": args.ignore_types,
         "detectors": results, "runtimes": runtimes}, indent=1) + "\n")
    print(md.split("## Misses")[0])


if __name__ == "__main__":
    main()
