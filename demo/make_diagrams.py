"""Diagrams for the explainer: solved pitch lines and model marks drawn over real contact frames, and a plan view.

Run demo/make_frames.py first (it writes frames/full/side.jpg).

    uv run python demo/make_diagrams.py

Reads the solved cameras (results/bicycle/cameras_v3.json), the consensus joint marks
(marks/bicycle/joints_consensus.json), each model's raw marks (consensus/raw/) and the pitch
template (pitchcam/template.py). Pitch lines are projected through each solved camera; joints are
the marks the models placed in that view at the moment of contact.

Writes demo/fig/*.svg (standalone) and demo/fig/figures.js (the same SVGs plus the figures quoted
in the copy, so the page works from file:// without fetch).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pitchcam.camera import Camera, triangulate  # noqa: E402
from pitchcam.template import soccer_penalty_area  # noqa: E402

OUT = ROOT / "demo" / "fig"
W, H = 1920, 1080
VIEWS = ["live", "side", "front", "low"]
VIEW_LABEL = {"live": "Main camera", "side": "Side camera", "front": "Far-end camera", "low": "Low camera"}
MODELS = ["argon", "neon", "astra", "sol", "opus"]
OUTLIER = "opus"
CONTACT = {"live": 273, "side": 3206, "front": 2664, "low": 3654}  # the journal (2026-12-17, section 4): this model marked the defender in the live view

KICK = ["kick_hip", "kick_knee", "kick_ank", "kick_toe"]
TRAIL = ["trail_hip", "trail_knee", "trail_ank", "trail_toe"]
ARM = ["reach_sho", "reach_elb", "reach_wri"]

STYLE = """<style>
.fg-frame{fill:#efeadf;stroke:#cfc7b6;stroke-width:1}
.fg-ln{fill:none;stroke:#1d2b4f;stroke-opacity:.55;stroke-width:1.1;stroke-linecap:round}
.fg-ln.fg-hi{stroke:#d9482b;stroke-opacity:1;stroke-width:2}
.fg-goal{fill:none;stroke:#1d2b4f;stroke-width:2;stroke-linecap:round}
.fg-bk{fill:none;stroke:#d9482b;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round}
.fg-bt{fill:none;stroke:#7b4bc4;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round}
.fg-ba{fill:none;stroke:#17203a;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.fg-jt{fill:#17203a}
.fg-ball{fill:#fff;stroke:#17203a;stroke-width:1.2}
.fg-loupe{fill:#f7f4ed;stroke:#17203a;stroke-width:1.2}
.fg-lead{fill:none;stroke:#17203a;stroke-width:.9;stroke-dasharray:3 3}
.fg-txt{font:600 13px/1 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif;fill:#17203a}
.fg-sub{font:400 12px/1 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif;fill:#4a5068}
.fg-dim{font:700 13px/1 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif;fill:#b8371d}
.fg-halo{paint-order:stroke;stroke:#f7f4ed;stroke-width:4px;stroke-linejoin:round}
.fg-ray{fill:none;stroke-width:1.4;stroke-linecap:round}
.fg-cam{fill:#17203a}
.fg-pt{fill:#d9482b;stroke:#fff;stroke-width:1.5}
.fg-dot{fill:#17203a;fill-opacity:.8}
.fg-out{fill:none;stroke:#d9482b;stroke-width:1.6}
.fg-outb{fill:none;stroke:#d9482b;stroke-width:1.3;stroke-dasharray:4 3}
.on-photo .fg-ln{stroke:#fff;stroke-opacity:.75;stroke-width:1.4}
.on-photo .fg-goal{stroke:#fff}
.on-photo .fg-ln.fg-hi{stroke:#ff5a2e;stroke-opacity:1;stroke-width:3}
.on-photo .fg-dot{fill:#fff;stroke:#17203a;stroke-width:1;fill-opacity:1}
.on-photo .fg-out{stroke:#ff5a2e;stroke-width:2.4}
.on-photo .fg-outb{stroke:#ff5a2e;stroke-width:2}
.fg-cons{fill:none;stroke:#17203a;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;stroke-opacity:.35}
</style>"""


def f(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def load_cams() -> dict[str, Camera]:
    raw = json.loads((ROOT / "results/bicycle/cameras_v3.json").read_text())
    return {v: Camera(c["focal"], np.array(c["rotation"]), np.array(c["position"]), tuple(c["size"]),
                      c.get("k1", 0.0), c.get("k2", 0.0)) for v, c in raw.items() if v in VIEWS}


def pitch_polylines(cam: Camera, names=None, margin=200):
    """Each template line (and the arc) as lists of on-image pixel runs."""
    t = soccer_penalty_area()
    items = {n: np.linspace(a, b, 48) for n, (a, b) in t.lines.items()}
    items["arc"] = t.curves["arc"]
    out = {}
    for n, pts in items.items():
        if names and n not in names:
            continue
        p = cam.project(np.asarray(pts, float))
        ok = np.isfinite(p).all(1) & (p[:, 0] > -margin) & (p[:, 0] < W + margin) & (p[:, 1] > -margin) & (p[:, 1] < H + margin)
        runs, cur = [], []
        for q, good in zip(p, ok):
            if good:
                cur.append(q)
            elif cur:
                runs.append(np.array(cur)); cur = []
        if cur:
            runs.append(np.array(cur))
        runs = [r for r in runs if len(r) > 1]
        if runs:
            out[n] = runs
    return out


def path(points, tf) -> str:
    q = [tf(p) for p in points]
    return "M" + " L".join(f"{f(x)},{f(y)}" for x, y in q)


def skeleton_marks(marks: dict[str, list[float]], tf, r=3.2) -> str:
    s = []
    g = lambda k: np.array(marks[k]) if k in marks else None  # noqa: E731
    hips = [g(k) for k in ("kick_hip", "trail_hip") if g(k) is not None]
    mid = np.mean(hips, 0) if hips else None
    arm = [g(k) for k in ARM if g(k) is not None]
    if g("head") is not None and g("reach_sho") is not None:
        s.append(f'<path class="fg-ba" d="{path([g("head"), g("reach_sho")], tf)}"/>')
    if len(arm) > 1:
        s.append(f'<path class="fg-ba" d="{path(arm, tf)}"/>')
    if mid is not None and g("reach_sho") is not None:
        s.append(f'<path class="fg-ba" d="{path([g("reach_sho"), mid], tf)}"/>')
    if len(hips) == 2:
        s.append(f'<path class="fg-ba" d="{path(hips, tf)}"/>')
    for chain, cls in ((TRAIL, "fg-bt"), (KICK, "fg-bk")):
        pts = [g(k) for k in chain if g(k) is not None]
        if len(pts) > 1:
            s.append(f'<path class="{cls}" d="{path(pts, tf)}"/>')
    for k, v in marks.items():
        if k == "ball":
            continue
        x, y = tf(v)
        s.append(f'<circle class="fg-jt" cx="{f(x)}" cy="{f(y)}" r="{f(r)}"/>')
    if "ball" in marks:
        x, y = tf(marks["ball"])
        s.append(f'<circle class="fg-ball" cx="{f(x)}" cy="{f(y)}" r="{f(r * 2.2)}"/>')
    return "\n".join(s)


def lines_svg(cam, tf, hi=(), goal_cls=True):
    s = []
    for n, runs in pitch_polylines(cam).items():
        cls = "fg-goal" if n in ("post_left", "post_right", "crossbar") and goal_cls else "fg-ln"
        if n in hi:
            cls += " fg-hi"
        for r in runs:
            s.append(f'<path class="{cls}" data-line="{n}" d="{path(r, tf)}"/>')
    return "\n".join(s)


def svg(w, h, body, title, desc, cls="") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {f(w)} {f(h)}" role="img" class="{cls}" '
            f'aria-labelledby="t d"><title id="t">{title}</title><desc id="d">{desc}</desc>{STYLE}{body}</svg>')


# ---------------------------------------------------------------------------- one camera view


def view_svg(view, cam, marks, scale=0.5, loupe=True, hi=(), dims=None, label=True, photo=None):
    """The camera's frame at `scale`, pitch lines projected through it, the marked joints, and a magnifier."""
    w, h = W * scale, H * scale
    tf = lambda p: (p[0] * scale, p[1] * scale)  # noqa: E731
    clip = f"clip-{view}-{int(scale*100)}-{'l' if loupe else 'n'}"
    body = [f'<defs><clipPath id="{clip}"><rect width="{f(w)}" height="{f(h)}"/></clipPath></defs>',
            f'<rect class="fg-frame" width="{f(w)}" height="{f(h)}"/>',
            f'<g clip-path="url(#{clip})">',
            (f'<image href="{photo}" width="{f(w)}" height="{f(h)}"/>' if photo else ""),
            lines_svg(cam, tf, hi), ("" if photo else skeleton_marks(marks, tf, r=1.8)), "</g>"]
    if dims:
        body.append(dims(tf))
    if loupe:
        xy = np.array(list(marks.values()))
        lo, hi_ = xy.min(0), xy.max(0)
        c = (lo + hi_) / 2
        side = max(hi_ - lo) * 1.35
        size = h * 0.62
        z = size / side
        # place the magnifier in the emptier half, vertically centred-ish
        px = 16 if c[0] * scale > w / 2 else w - size - 16
        py = (h - size) / 2 + (h * 0.08 if c[1] * scale < h / 2 else -h * 0.08)
        ox, oy = c[0] - side / 2, c[1] - side / 2
        tz = lambda p: (px + (p[0] - ox) * z, py + (p[1] - oy) * z)  # noqa: E731
        lc = f"{clip}-z"
        # leader from the player to the magnifier
        sx, sy = tf(c)
        bx = px if px > sx else px + size
        body += [f'<rect class="fg-lead" x="{f(sx - side*scale/2)}" y="{f(sy - side*scale/2)}" width="{f(side*scale)}" height="{f(side*scale)}"/>',
                 f'<path class="fg-lead" d="M{f(sx + (side*scale/2 if bx > sx else -side*scale/2))},{f(sy)} L{f(bx)},{f(py + size/2)}"/>',
                 f'<defs><clipPath id="{lc}"><rect x="{f(px)}" y="{f(py)}" width="{f(size)}" height="{f(size)}" rx="6"/></clipPath></defs>',
                 f'<rect class="fg-loupe" x="{f(px)}" y="{f(py)}" width="{f(size)}" height="{f(size)}" rx="6"/>',
                 f'<g clip-path="url(#{lc})">', lines_svg(cam, tz, hi), skeleton_marks(marks, tz, r=3.2), "</g>",
                 f'<text class="fg-sub fg-halo" x="{f(px + 8)}" y="{f(py + size - 9)}">×{z / scale:.0f}</text>']
    if label:
        body.append(f'<text class="fg-txt fg-halo" x="12" y="22">{VIEW_LABEL[view]}</text>')
    return w, h, "\n".join(body)


# ---------------------------------------------------------------------------- dimensions on the side view


def dims_side(cam):
    t = soccer_penalty_area()
    labels = [("box_left", "16.5 m", (0, -14)), ("six_left", "5.5 m", (0, -12)),
              ("crossbar", "7.32 m", (0, -12)), ("post_left", "2.44 m", (14, 0))]

    def draw(tf):
        s = []
        for n, txt, (dx, dy) in labels:
            a, b = (np.array(p, float) for p in t.lines[n])
            p = cam.project(np.array([(a + b) / 2]))[0]
            x, y = tf(p)
            anchor = "start" if dx > 0 else "middle"
            s.append(f'<text class="fg-dim fg-halo" text-anchor="{anchor}" x="{f(x + dx)}" y="{f(y + dy)}">{txt}</text>')
        return "\n".join(s)
    return draw


# ---------------------------------------------------------------------------- sight lines, plan view


def rays_svg(cams, J, joint="kick_toe"):
    views = VIEWS
    px = np.array([J[v][joint]["xy"] for v in views])
    sig = np.array([J[v][joint]["sigma"] for v in views])
    X, _ = triangulate([cams[v] for v in views], px, sig)
    miss = {}
    for v, p in zip(views, px):
        c = cams[v]
        d = c.rays(np.array([p]))[0]
        r = X - c.position
        miss[v] = float(np.linalg.norm(r - d * (r @ d)))
    # plan: world x to the right, world y up. Range chosen to hold every camera.
    x0, x1, y0, y1 = -8.0, 118.0, -66.0, 40.0
    S = 6.0
    w, h = (x1 - x0) * S, (y1 - y0) * S
    tf = lambda p: ((p[0] - x0) * S, (y1 - p[1]) * S)  # noqa: E731
    t = soccer_penalty_area()
    body = [f'<rect class="fg-frame" width="{f(w)}" height="{f(h)}" style="fill:#e9eddf;stroke:none"/>']
    # pitch (this half) as a faint green band
    a, b = tf((0.06, 33.94)), tf((52.5, -33.94))
    body.append(f'<rect x="{f(a[0])}" y="{f(a[1])}" width="{f(b[0]-a[0])}" height="{f(b[1]-a[1])}" style="fill:#dfe6cf"/>')
    for n, (p, q) in t.lines.items():
        if n in ("post_left", "post_right", "crossbar"):
            continue
        body.append(f'<path class="fg-ln" d="{path([p, q], tf)}"/>')
    body.append(f'<path class="fg-ln" d="{path(t.curves["arc"], tf)}"/>')
    body.append(f'<path class="fg-goal" style="stroke-width:3" d="{path([t.lines["post_left"][0], t.lines["post_right"][0]], tf)}"/>')
    colours = {"live": "#1d2b4f", "side": "#7b4bc4", "front": "#2f7d6b", "low": "#b8371d"}
    for v in views:
        c = cams[v]
        body.append(f'<path class="fg-ray" style="stroke:{colours[v]}" d="{path([c.position[:2], X[:2]], tf)}"/>')
    for v in views:
        c = cams[v]
        x, y = tf(c.position[:2])
        dist = float(np.linalg.norm(c.position - X))
        anchor = "end" if x > w - 120 else "start"
        dx = -12 if anchor == "end" else 12
        body.append(f'<circle class="fg-cam" cx="{f(x)}" cy="{f(y)}" r="6" style="fill:{colours[v]}"/>')
        body.append(f'<text class="fg-txt fg-halo" x="{f(x + dx)}" y="{f(y - 4)}" text-anchor="{anchor}">{VIEW_LABEL[v]}</text>')
        body.append(f'<text class="fg-sub fg-halo" x="{f(x + dx)}" y="{f(y + 12)}" text-anchor="{anchor}">{dist:.0f} m away</text>')
    xx, yy = tf(X[:2])
    body.append(f'<circle class="fg-pt" cx="{f(xx)}" cy="{f(yy)}" r="6"/>')
    # magnifier: 40 cm across, plan view, around the joint
    R = 0.2
    size = 300
    lx, ly = w - size - 24, 24
    z = size / (2 * R)
    tz = lambda p: (lx + (p[0] - (X[0] - R)) * z, ly + ((X[1] + R) - p[1]) * z)  # noqa: E731
    body += [f'<defs><clipPath id="rz"><rect x="{f(lx)}" y="{f(ly)}" width="{size}" height="{size}" rx="6"/></clipPath></defs>',
             f'<path class="fg-lead" d="M{f(xx)},{f(yy)} L{f(lx)},{f(ly + size)}"/>',
             f'<rect class="fg-loupe" x="{f(lx)}" y="{f(ly)}" width="{size}" height="{size}" rx="6"/>',
             '<g clip-path="url(#rz)">']
    for v in views:
        c = cams[v]
        d = c.rays(np.array([px[views.index(v)]]))[0]
        s0 = (X - c.position) @ d
        seg = [c.position + d * (s0 - 3), c.position + d * (s0 + 3)]
        body.append(f'<path class="fg-ray" style="stroke:{colours[v]};stroke-width:2" d="{path([q[:2] for q in seg], tz)}"/>')
    cx, cy = tz(X[:2])
    body += [f'<circle class="fg-pt" cx="{f(cx)}" cy="{f(cy)}" r="7"/>', "</g>",
             f'<text class="fg-sub fg-halo" x="{f(lx + 10)}" y="{f(ly + size - 12)}">40 cm across, seen from above</text>']
    desc = ("Plan of the pitch from above. A sight line runs from each of four solved cameras towards the kicking foot. "
            "They meet at one point, which is where the foot was. " +
            " ".join(f"{VIEW_LABEL[v]}: {np.linalg.norm(cams[v].position - X):.0f} m away, its line passes {miss[v]*100:.1f} cm from the point." for v in views))
    return svg(w, h, "\n".join(body), "Sight lines from four cameras crossing at the kicking foot", desc, "fig-rays"), X, miss


# ---------------------------------------------------------------------------- the vote, live view


def model_points(view):
    pts = {}
    for m in MODELS:
        per = {}
        for rot in (0, 90):
            p = ROOT / f"consensus/raw/{m}__{view}__{rot}.json"
            if not p.exists():
                continue
            for k, v in json.loads(p.read_text()).get("points", {}).items():
                if v and v.get("xy_frame") and v.get("status") in ("visible", "occluded"):
                    per.setdefault(k, []).append(v["xy_frame"])
        pts[m] = {k: np.mean(v, 0) for k, v in per.items()}
    return pts


def contact_frame(view):
    import cv2
    cap = cv2.VideoCapture(str(ROOT / "video/pulisic-bicycle-kick.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, CONTACT[view])
    ok, f = cap.read()
    assert ok
    return f


def vote_crop(view, ox, oy, side, size):
    """The real frame under the vote figure, cut at full resolution."""
    import cv2
    f = contact_frame(view)
    m = np.float32([[size / side, 0, -ox * size / side], [0, size / side, -oy * size / side]])
    img = cv2.warpAffine(f, m, (size, size), flags=cv2.INTER_CUBIC)
    (ROOT / "demo/frames/full").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ROOT / f"demo/frames/full/{view}_vote.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return f"frames/full/{view}_vote.jpg"


def vote_svg(cam, J, view="live"):
    marks = {k: v["xy"] for k, v in J[view].items()}
    pts = model_points(view)
    allp = np.array([p for m in pts.values() for p in m.values()] + list(marks.values()))
    lo, hi_ = allp.min(0), allp.max(0)
    c = (lo + hi_) / 2
    side = max(hi_ - lo) * 1.25
    size = 640
    z = size / side
    ox, oy = c[0] - side / 2, c[1] - side / 2
    tz = lambda p: ((p[0] - ox) * z, (p[1] - oy) * z)  # noqa: E731
    crop = vote_crop(view, ox, oy, side, size)
    body = [f'<rect class="fg-loupe" width="{size}" height="{size}" rx="8"/>',
            '<defs><clipPath id="vz"><rect width="640" height="640" rx="8"/></clipPath></defs><g clip-path="url(#vz)">',
            f'<image href="{crop}" width="{size}" height="{size}" preserveAspectRatio="none"/>']
    # the agreeing models: small dots per joint
    for m in MODELS:
        if m == OUTLIER:
            continue
        for k, p in pts[m].items():
            x, y = tz(p)
            body.append(f'<circle class="fg-dot" cx="{f(x)}" cy="{f(y)}" r="2.6"/>')
    # consensus skeleton
    body.append(skeleton_marks(marks, tz, r=4.5))
    # the outlier: rings joined by dashes
    o = pts[OUTLIER]
    g = lambda k: o.get(k)  # noqa: E731
    for chain in (["head", "reach_sho", "reach_elb", "reach_wri"], KICK, TRAIL, ["kick_hip", "trail_hip"]):
        q = [g(k) for k in chain if g(k) is not None]
        if len(q) > 1:
            body.append(f'<path class="fg-outb" d="{path(q, tz)}"/>')
    for k, p in o.items():
        x, y = tz(p)
        body.append(f'<circle class="fg-out" cx="{f(x)}" cy="{f(y)}" r="6"/>')
    body.append("</g>")
    # labels
    oc = np.mean(list(o.values()), 0)
    ox_, oy_ = tz(oc)
    mc = tz(np.mean(list(marks.values()), 0))
    body.append(f'<text class="fg-dim fg-halo" x="{f(ox_)}" y="{f(min(oy_ + 150, size - 40))}" text-anchor="middle">One model: dropped</text>')
    body.append(f'<text class="fg-txt fg-halo" x="{f(mc[0])}" y="{f(max(mc[1] - 150, 30))}" text-anchor="middle">The others agree</text>')
    n_dropped = sum(1 for k, v in J[view].items() if OUTLIER in v.get("dropped", []))
    desc = (f"Main-camera frame at contact, magnified at the moment of contact. Four models' marks cluster on the scorer and make up "
            f"the skeleton. A fifth model's marks, drawn as rings joined by dashes, sit on a different body. "
            f"The vote dropped {n_dropped} of its points.")
    return svg(size, size, "\n".join(body), "One model marked the wrong player; the vote dropped it", desc, "fig-vote on-photo"), n_dropped


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cams = load_cams()
    J = json.loads((ROOT / "marks/bicycle/joints_consensus.json").read_text())
    figs, facts = {}, {}
    marks = {k: p["xy"] for k, p in J["side"].items()}
    w, h, body = view_svg("side", cams["side"], marks, scale=0.5, loupe=False,
                          hi=("box_left", "six_left", "crossbar", "post_left", "box_front", "six_front", "goal_line", "post_right"),
                          dims=dims_side(cams["side"]), photo="frames/full/side.jpg")
    figs["lines_side"] = svg(w, h, body, "Pitch lines of known size, side camera",
                             "The side camera's frame at contact with the solved pitch lines drawn over it. The penalty box, six-yard box and goal are highlighted with "
                             "their standard sizes: 16.5 m, 5.5 m, a 7.32 m wide goal and 2.44 m high posts.", "fig-view on-photo")
    figs["rays"], X, miss = rays_svg(cams, J)
    figs["vote"], n_drop = vote_svg(cams["live"], J)
    facts["rays_joint"] = "kick_toe"
    facts["rays_miss_cm"] = {v: round(m * 100, 1) for v, m in miss.items()}
    facts["rays_max_miss_cm"] = round(max(miss.values()) * 100, 1)
    facts["cam_dist_m"] = {v: round(float(np.linalg.norm(cams[v].position - X))) for v in VIEWS}
    facts["vote_dropped"] = n_drop
    facts["joints_per_view"] = len(J["live"])
    for k, s in figs.items():
        (OUT / f"{k}.svg").write_text(s)
    (OUT / "figures.js").write_text("// generated by demo/make_diagrams.py; do not edit\nwindow.FIGS = "
                                    + json.dumps(figs) + ";\nwindow.FIG_FACTS = " + json.dumps(facts) + ";\n")
    print(json.dumps(facts, indent=1))
    print("wrote", ", ".join(sorted(figs)))


if __name__ == "__main__":
    main()
