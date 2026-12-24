def _views(rows):
    return [dict(v, people=[{k: np.array(x, float) if k in ("xy", "conf", "toes", "toe_conf") else x for k, x in p.items()} for p in v["people"]]) for v in rows]


def _plain(x):
    """Nothing but what JSON knows."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_plain(v) for v in x]
    return x.item() if isinstance(x, np.generic) else _plain(x.tolist()) if isinstance(x, np.ndarray) else x


def _answer(rows):
    e = _plain(solve(_views(rows)))
    return {"body": e, "joints": e["joints"] or [], "verdict": e["verdict"]}


def run_body(self, views):
    """views: [{shot, camera, score, people: [{xy, conf, score, turn}]}], pixels of a 1920x1080 picture"""
    return _answer(views)


def run_views(self, people, cameras):
    """people: one list a picture. cameras: {shot, camera, score, size: [w, h]} a picture; a picture without a camera is left out."""
    rows = []
    for found, c in zip(people, cameras):
        if c and c.get("camera"):
            k = np.array([1920 / c["size"][0], 1080 / c["size"][1]])
            rows.append({"shot": c["shot"], "camera": c["camera"], "score": c.get("score"), "people": [dict(p, xy=np.array(p["xy"], float) * k) for p in found or []]})
    return _answer(rows)
