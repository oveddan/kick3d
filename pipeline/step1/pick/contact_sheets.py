"""One contact sheet per shot, one whole-video sheet, and cheap picture measures. No model, no network.

    pipeline/workflow/.venv/bin/python pipeline/step1/pick/contact_sheets.py [VIDEO_ID ...] [--shots cuts|testset|FILE.json]
--shots cuts (default) runs the whole-clip cut finder pipeline/workflow/cuts/cut_clip.py; testset reads pipeline/step1/testset/<id>.json;
FILE.json is {"shots": [{start, end}]} (one video only; end is inclusive unless the file has "end_exclusive": true). Writes sheets/<id>/*.jpg and out/<id>/shots.json.
--video-sheet-only rebuilds sheets/<id>/video.jpg from the shot sheets already there (no video decode, nothing else touched).
"""
import argparse
import json
import shutil
import sys

sys.dont_write_bytecode = True  # importing the cut finder must not write into pipeline/workflow/
import cv2
import numpy as np

from common import OUT, ROOT, SHEETS, TESTSET, VIDEOS, inclusive_ranges, video_id_of, video_path, write_json

TILES, TILE_W, LINE_SAMPLES = 6, 480, 5
VIDEO_TILES, THUMB_W, VIDEO_COLUMNS = (2, 4, 6), 240, 2  # whole-video sheet: thumbnails per shot, their width, shots per row
REFINE_FRAMES = 8


def scan(path):
    """Fingerprint every frame."""
    sys.path.insert(0, str(ROOT / "workflow" / "cuts"))
    from cut_common import fingerprint
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    hists, greys = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, g = fingerprint(frame)
        hists.append(h)
        greys.append(g)
    if not hists:
        raise SystemExit("no frames read from %s" % path)
    return fps, np.stack(hists), np.stack(greys)


def grab(path, wanted):
    """{frame index: picture} for the wanted 0-based indices, by sequential decode (seeking is not exact)."""
    cap = cv2.VideoCapture(str(path))
    out, i, last = {}, 0, max(wanted)
    while i <= last and cap.grab():
        if i in wanted:
            out[i] = cap.retrieve()[1]
        i += 1
    return out


def spread(a, b, n):
    """n frames evenly spaced inside [a, b] (middles of n equal parts, so fades at the ends are avoided)."""
    return [a + int((b - a + 1) * (k + 0.5) / n) for k in range(n)]


def green_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (32, 50, 40), (90, 255, 255))


def pitch_lines(bgr):
    """(number, total length / picture width) of long bright thin lines lying on green."""
    small = cv2.resize(bgr, (960, round(bgr.shape[0] * 960 / bgr.shape[1])), interpolation=cv2.INTER_AREA)
    green = green_mask(small)
    # close over the lines themselves, then pull back from the edge of the pitch (ad boards, crowd)
    pitch = cv2.erode(cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), np.ones((11, 11), np.uint8))
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ridge = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    mask = cv2.bitwise_and(((ridge > 25) * 255).astype(np.uint8), pitch)
    found = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=60, minLineLength=100, maxLineGap=8)
    segments = [] if found is None else found.reshape(-1, 4)
    kept = []  # both edges of one painted line, and broken pieces of it, count once
    for x1, y1, x2, y2 in sorted(segments, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        d = np.array([x2 - x1, y2 - y1], float)
        length = float(np.linalg.norm(d))
        normal = np.array([-d[1], d[0]]) / length
        mid = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        if not any(abs(float(normal @ k[0])) < 0.09 and abs(float((mid - k[1]) @ normal)) < 12 for k in kept):
            kept.append((d / length, mid, length))
    return len(kept), sum(k[2] for k in kept) / small.shape[1]


def tile(frame, width, text):
    out = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(out, (0, 0), (w + 10, h + 12), (0, 0, 0), -1)
    cv2.putText(out, text, (5, h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(out, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def grid(tiles, columns):
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    return np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])


def video_sheet(video_id, shots):
    """sheets/<id>/video.jpg: one block per shot (3 thumbnails cut from its sheet, each marked S<number>), in time order."""
    folder = SHEETS / video_id
    blocks = []
    for r in shots:
        sheet = cv2.imread(str(folder / ("shot_%d.jpg" % r["n"])))
        if sheet is None:
            raise SystemExit("missing %s" % (folder / ("shot_%d.jpg" % r["n"])))
        th, tw = sheet.shape[0] // 3, sheet.shape[1] // 2
        thumbs = []
        for k in VIDEO_TILES:
            row, col = divmod(k - 1, 2)
            cut = sheet[row * th:(row + 1) * th, col * tw:(col + 1) * tw]
            thumb = cv2.resize(cut, (THUMB_W, round(th * THUMB_W / tw)), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (112, 24), (0, 0, 0), -1)  # covers the tile's own number
            cv2.putText(thumb, "S%d" % r["n"], (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            thumbs.append(thumb)
        blocks.append(cv2.copyMakeBorder(np.hstack(thumbs), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    cv2.imwrite(str(folder / "video.jpg"), grid(blocks, VIDEO_COLUMNS), [cv2.IMWRITE_JPEG_QUALITY, 85])


def refine_window(shot, contact_tile):
    """REFINE_FRAMES frame numbers spanning one tile spacing each side of the chosen tile, inside the shot."""
    centre = shot["tile_frames"][contact_tile - 1]
    spacing = (shot["end"] - shot["start"] + 1) / float(TILES)
    lo, hi = max(shot["start"], round(centre - spacing)), min(shot["end"], round(centre + spacing))
    return [int(round(lo + (hi - lo) * k / (REFINE_FRAMES - 1.0))) for k in range(REFINE_FRAMES)]


def refine_sheet(video, frames, path):
    pictures = grab(video, set(frames))
    cv2.imwrite(str(path), grid([tile(pictures[f], TILE_W, "tile %d  frame %d" % (k + 1, f)) for k, f in enumerate(frames)], 2),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def shots_from(source, video_id, fps, hist, grey):
    if source == "cuts":
        from cut_clip import find_shots
        return [{"start": a, "end": b, "cut": kind} for a, b, kind in find_shots(hist, grey, fps)[0]], "cuts"
    path = TESTSET / (video_id + ".json") if source == "testset" else source
    with open(str(path)) as f:
        data = json.load(f)
    shots = inclusive_ranges(data["shots"], data.get("end_exclusive", False))
    n = len(hist)
    return [{"start": int(s["start"]), "end": min(int(s["end"]), n - 1), "cut": "given"} for s in shots if s["start"] < n], str(source)


def build(video_id, source):
    path = video_path(video_id)
    fps, hist, grey = scan(path)
    shots, source = shots_from(source, video_id, fps, hist, grey)
    step = np.concatenate([[0.0], np.abs(np.diff(grey, axis=0)).mean((1, 2))])
    tiles = [spread(s["start"], s["end"], TILES) for s in shots]
    samples = [spread(s["start"], s["end"], LINE_SAMPLES) for s in shots]
    pictures = grab(path, {i for group in tiles + samples for i in group})
    folder = SHEETS / video_id
    shutil.rmtree(str(folder), ignore_errors=True)
    folder.mkdir(parents=True)
    rows = []
    for n, (s, frames, sample) in enumerate(zip(shots, tiles, samples)):
        a, b = s["start"], s["end"]
        cv2.imwrite(str(folder / ("shot_%d.jpg" % n)),
                    grid([tile(pictures[f], TILE_W, "tile %d  frame %d" % (k + 1, f)) for k, f in enumerate(frames)], 2),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        lines = [pitch_lines(pictures[f]) for f in sample]
        rows.append(dict(s, n=n, frames=b - a + 1, seconds=round((b - a + 1) / fps, 2),
                         motion=round(float(step[a + 1:b + 1].mean()) if b > a else 0.0, 4),
                         green=round(float(np.mean([(green_mask(pictures[f]) > 0).mean() for f in sample])), 3),
                         line_count=round(float(np.median([x[0] for x in lines])), 1),
                         line_length=round(float(np.median([x[1] for x in lines])), 2), tile_frames=frames))
    video_sheet(video_id, rows)
    write_json(OUT / video_id / "shots.json",
               {"video_id": video_id, "video": str(path), "fps": fps, "n_frames": len(hist), "source": source, "shots": rows})
    print("%s: %d frames at %.2f fps, %d shots (%s)" % (video_id, len(hist), fps, len(rows), source))
    for r in rows:
        print("  %2d %5d-%5d %6.2fs motion %.3f green %.2f lines %4.1f len %.2f" % (
            r["n"], r["start"], r["end"], r["seconds"], r["motion"], r["green"], r["line_count"], r["line_length"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", default=list(VIDEOS))
    ap.add_argument("--shots", default="cuts")
    ap.add_argument("--video-sheet-only", action="store_true")
    args = ap.parse_args()
    ids = [video_id_of(v) for v in args.videos]
    if args.video_sheet_only:
        for vid in ids:
            video_sheet(vid, json.loads((OUT / vid / "shots.json").read_text())["shots"])
            print("%s: %s" % (vid, SHEETS / vid / "video.jpg"))
        sys.exit(0)
    if args.shots not in ("cuts", "testset") and len(ids) != 1:
        ap.error("--shots FILE works with one video")
    for name, vid in zip(args.videos, ids):
        VIDEOS.setdefault(vid, str(video_path(name)))
        build(vid, args.shots)
