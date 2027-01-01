import json
import re

# build.py puts here, copied from the live chain: CONSOLIDATE_PROMPT, ENUMS, KINDS, MAIN_KINDS, shot_lines, span
VIDEO_TILES, THUMB_W, VIDEO_COLUMNS = (2, 4, 6), 240, 2
SURE, PICTURE_HIGH = 0.75, 0.7


def _json(text):
    try:
        return json.loads(re.search(r"\{.*\}", str(text), re.S).group(0))
    except (AttributeError, ValueError):
        return {}


def run_label(self, answer):
    """What the model says one shot shows (the live picker's checks). An answer that breaks them is given back empty."""
    d = _json(answer)
    tile = d.get("contact_tile")
    good = (all(d.get(k) in v for k, v in ENUMS.items()) and isinstance(d.get("kick_visible"), bool) and isinstance(d.get("slow_motion"), bool)
            and isinstance(d.get("description"), str) and (tile is None or tile in (1, 2, 3, 4, 5, 6)))
    if not good:
        return {"label": {}, "kick_seen": False}
    return {"label": {k: d.get(k) for k in ("description", "kind", "framing", "kick_visible", "contact_tile", "slow_motion", "confidence")}, "kick_seen": bool(d["kick_visible"] or tile is not None)}


def run_whole(self, sheets, labels, shots, fps):
    """All shots together: one picture with three thumbnails a shot, and the text of the whole-video question."""
    blocks = []
    for s, sheet in zip(shots, sheets):
        sheet = sheet.numpy_image
        th, tw = sheet.shape[0] // 3, sheet.shape[1] // 2
        thumbs = []
        for k in VIDEO_TILES:
            row, col = divmod(k - 1, 2)
            thumb = cv2.resize(sheet[row * th:(row + 1) * th, col * tw:(col + 1) * tw], (THUMB_W, round(th * THUMB_W / tw)), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (112, 24), (0, 0, 0), -1)
            cv2.putText(thumb, "S%d" % s["n"], (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            thumbs.append(thumb)
        blocks.append(cv2.copyMakeBorder(np.hstack(thumbs), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    blocks += [np.zeros_like(blocks[0])] * (-len(blocks) % VIDEO_COLUMNS)
    picture = np.vstack([np.hstack(blocks[i:i + VIDEO_COLUMNS]) for i in range(0, len(blocks), VIDEO_COLUMNS)])
    prompt = CONSOLIDATE_PROMPT % shot_lines(shots, {span(s): x for s, x in zip(shots, labels) if x}, fps)
    return {"picture": WorkflowImageData.copy_and_replace(origin_image_data=sheets[0], numpy_image=picture), "prompt": prompt}


def run_picks(self, labels, kick_seen, answer, shots):
    """The live picker's rule: a shot in which a kick is seen is picked; another is left out only on a confident no of the whole-video call."""
    d = _json(answer)
    verdicts = {x.get("shot"): x for x in d.get("shots", []) if x.get("kind") in KINDS and isinstance(x.get("shows_main_action"), bool)}
    main = next((set(c["shots"]) for c in d.get("clusters", []) if c.get("id") == d.get("main_cluster")), set())
    out = []
    for s, label, seen in zip(shots, labels, kick_seen):
        v, why = verdicts.get(s["n"]), "a kick is seen in the shot"
        yes = bool(seen)
        if not yes and not label:
            why = "no usable answer about the shot"
        elif not yes:
            cheap = 0.55 * min(s["green"] / 0.5, 1.0) + 0.25 * min(s["line_length"], 1.0) + 0.20 * min(s["seconds"] / 3.0, 1.0)
            no = v is not None and not (v["shows_main_action"] or s["n"] in main) and v["kind"] not in MAIN_KINDS and v.get("confidence", 0) >= SURE \
                and not (cheap >= PICTURE_HIGH and label["kind"] in ("live_play", "replay"))
            yes, why = not no, v.get("reason", "") if v else "no answer from the whole-video call: kept"
        out.append({"shot": s["n"], "picked": yes, "why": why, "kind": v["kind"] if v else label.get("kind"), "description": label.get("description")})
    return {"picks": out}


def run_coarse(self, tile_answer, frames):
    """The coarse contact frame of one shot: the tile the model names, as a frame number of the video."""
    d = _json(tile_answer)
    tile = d.get("contact_tile")
    return {"frame": frames[tile - 1] if isinstance(tile, int) and 1 <= tile <= len(frames) else None, "confidence": d.get("confidence")}


def run_scoring_contact(self, tile_answer, frames):
    """The tile of the scoring contact as a frame number of the video, None if the shot does not show it. `seen`: what it shows, None if the answer cannot be read.
    `ball_in_net`: the frame in which the ball is in the goal, where the question asked for it.
    `candidates`: the moments it may be, the likeliest first, each {frame, shows}; the first is `frame`. One if the question asked for one."""
    d = _json(tile_answer)

    def frame_of(tile):
        return frames[tile - 1] if type(tile) is int and 1 <= tile <= len(frames) else None
    seen, listed = d.get("seen"), d.get("candidates")
    if isinstance(listed, list):
        named = [(frame_of(one.get("contact_tile")), one.get("shows")) for one in listed if isinstance(one, dict)]
        seen = "scoring_contact" if any(frame is not None for frame, _ in named) else "no_touch"
    else:
        named = [(frame_of(d.get("contact_tile")), None)] if seen == "scoring_contact" else []
    candidates = [{"frame": frame, "shows": shows if isinstance(shows, str) else None} for frame, shows in named if frame is not None]
    return {"frame": candidates[0]["frame"] if candidates else None, "ball_in_net": frame_of(d.get("ball_in_net_tile")),
            "seen": seen if isinstance(seen, str) else None, "candidates": candidates}
