"""Draws docs/how_it_runs_activity*.html: the run as a UML activity diagram with two swimlanes.

    python3 docs/tools/how_it_runs_activity.py ORDER FILE      ORDER: normal, early or per_shot
    python3 docs/tools/how_it_runs_activity.py all             the page of every order, and the main one

A page has two slides, the overview and "inside one shot" (FILE#inside), and no script. Order, lanes
and what runs side by side follow the three chain classes of pipeline/workflows_run/run.py (KickChain,
EarlyKickChain, PerShotKickChain), pipeline/body_solver/run_hook.patch and pipeline/whole_move/run.py. Before a page is
written, the Workflow names on it are checked against STEPS in pipeline/workflows_run/run.py.
"""
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
MAIN_ORDER = "per_shot"  # what how_it_runs_activity.html shows

HOSTED, LAPTOP = "hosted", "laptop"
ONLY_WITH_HOSTED_CUTS = {"video-to-pieces", "kick3d-piece-cuts", "kick3d-join-cuts"}

# Seconds of one call: the middle of all calls in the Serie A runs of that order, 2026-12-29 (normal:
# the six runs of experiments/local_vs_hosted; early: three runs; per_shot: one run). "ball" is the
# whole ball step: the seconds in the run's ball event, with --per-shot of the first early one.
SECONDS = {
    "normal": {
        "video-to-shots": 5.5, "sheet-frames": 2.0, "kick3d-sheets": 6.3, "kick3d-contact": 4.8,
        "kick3d-pick": 54, "contact-frames": 2.0, "kick3d-contact-exact": 25, "contact-to-camera": 8.3,
        "follow-camera": 1.0, "kicker-crops": 0.01, "kick3d-picture": 1.5, "contact-toes": 0.2,
        "kick3d-motion-joints": 1.6, "view-to-numbers": 5.0, "kick3d-body": 5.4,
        "kick3d-motion-further": 12, "ball-crops": 0.3, "ball": 13, "kick3d-combine": 0.7},
    "early": {
        "video-to-shots": 5.6, "sheet-frames": 2.2, "kick3d-sheets": 4.7, "kick3d-contact": 4.4,
        "kick3d-pick": 34, "contact-frames": 1.5, "kick3d-contact-exact": 21, "contact-to-camera": 20,
        "follow-camera": 1.3, "kicker-crops": 0.01, "kick3d-picture": 1.3, "contact-toes": 0.2,
        "kick3d-motion-joints": 1.4, "view-to-numbers": 4.2, "kick3d-body": 4.7,
        "kick3d-motion-further": 14, "ball-crops": 0.4, "ball": 16, "kick3d-combine": 0.5},
    "per_shot": {
        "video-to-shots": 9.2, "sheet-frames": 3.2, "kick3d-sheets": 3.7, "kick3d-contact": 4.3,
        "kick3d-pick": 12, "contact-frames": 2.0, "kick3d-contact-exact": 18, "contact-to-camera": 19,
        "follow-camera": 1.9, "kicker-crops": 0.01, "kick3d-picture": 1.3, "contact-toes": 0.4,
        "kick3d-motion-joints": 1.1, "view-to-numbers": 13, "kick3d-body": 2.3,
        "kick3d-motion-further": 4.4, "ball-crops": 0.3, "ball": 11, "kick3d-combine": 0.7},
}
MEASURED_ON = {"normal": "six runs", "early": "three runs", "per_shot": "one run"}
ANGLES = {"normal": "16 shots, 13 show the kick, 11 with a contact, 5 with a camera",
          "early": "16 shots, 13 show the kick, 6 with a camera",
          "per_shot": "16 shots, 13 show the kick, 11 with a contact, 5 with a camera"}
ORDER_IN_WORDS = {"normal": "labels first", "early": "contact before the labels are in",
                  "per_shot": "one pipeline a shot"}

# The four places of a box across the two lanes: left edge, width.
LAPTOP_LEFT, LAPTOP_RIGHT = (48, 420), (500, 420)
HOSTED_LEFT, HOSTED_RIGHT, HOSTED_WIDE = (990, 410), (1470, 380), (990, 860)
CORRIDOR = 1874  # x of lines that go down past everything in the hosted lane
LANES = ((24, 928, LAPTOP, "This laptop"), (968, 928, HOSTED, "Roboflow, hosted"))


def in_seconds(value: float) -> str:
    """A time as it is written beside an activity."""
    if value < 0.1:
        return "<0.1 s"
    return "%.0f s" % value if value >= 2 else "%.1f s" % value


class Box:
    """A drawn activity: where lines can meet it."""

    def __init__(self, left: float, top: float, width: float, height: float) -> None:
        self.left, self.top, self.width, self.height = left, top, width, height
        self.right, self.bottom = left + width, top + height
        self.middle, self.centre = top + height / 2, left + width / 2


class Slide:
    """The SVG of one slide, and the Workflow names on it."""

    def __init__(self, order: str) -> None:
        self.order, self.under, self.parts, self.names = order, [], [], []

    def text(self, x: float, y: float, style: str, words: str, anchor: str = "start") -> None:
        """One line of text."""
        self.parts.append('<text x="%g" y="%g" class="%s" text-anchor="%s">%s</text>' % (
            x, y, style, anchor, escape(words)))

    def rectangle(self, left: float, top: float, width: float, height: float, style: str,
                  corner: float = 10, behind: bool = False) -> None:
        """A box without text."""
        (self.under if behind else self.parts).append(
            '<rect x="%g" y="%g" width="%g" height="%g" rx="%g" class="%s"/>' % (
                left, top, width, height, corner, style))

    def bar(self, left: float, top: float, width: float, height: float = 8) -> Box:
        """A fork or join."""
        self.rectangle(left, top, width, height, "bar", 2)
        return Box(left, top, width, height)

    def line(self, *points: tuple[float, float], arrow: bool = True) -> None:
        """A flow along these corners, which are rounded."""
        path = "M%g %g" % points[0]
        for before, corner, after in zip(points, points[1:], points[2:]):
            ways = []
            for end in (before, after):
                across, down = end[0] - corner[0], end[1] - corner[1]
                length = max(abs(across), abs(down), 1)
                step = min(9, length / 2) / length
                ways.append((corner[0] + across * step, corner[1] + down * step))
            path += "L%g %gQ%g %g %g %g" % (*ways[0], *corner, *ways[1])
        path += "L%g %g" % points[-1]
        self.under.append('<path d="%s" class="flow%s"/>' % (path, " arrow" if arrow else ""))

    def activity(self, place: tuple[float, float], top: float, height: float, lane: str,
                 title: str, lines: tuple[str, ...] = (), names: tuple[str, ...] = (),
                 tag: str = "", seconds: str = "", light: bool = False) -> Box:
        """An activity. names: its Workflows, counted; lines: plain words under the title."""
        left, width = place
        self.rectangle(left, top, width, height, lane + (" light" if light else ""),
                       10 if light else 16)
        inside, right = left + 16, left + width - 14
        y = top + (22 if light else 24)
        self.text(inside, y, "light-title" if light else "title", title)
        if seconds:
            self.text(right, y, "time", seconds, "end")
        for words in lines:
            y += 20
            self.text(inside, y, "words", words)
        if names:
            y += 21
            self.text(inside, y, "name", "  ".join(names))
            self.names += names
        if tag:
            tag_width = 9 * len(tag) + 18
            self.rectangle(right - tag_width + 4, top + height - 31, tag_width, 23, "tag", 11.5)
            self.text(right - tag_width / 2 + 4, top + height - 14, "tag-words", tag, "middle")
        return Box(left, top, width, height)

    def of(self, name: str) -> str:
        """The typical seconds of a Workflow."""
        return in_seconds(SECONDS[self.order][name])

    def frame(self, title: str, corner: str) -> None:
        """Title and lanes."""
        self.text(24, 46, "headline", title)
        self.text(1896, 44, "corner", corner, "end")
        for left, width, lane, words in LANES:
            self.rectangle(left, 66, width, 958, "lane", 6, behind=True)
            self.rectangle(left, 66, width, 32, "lane-head-" + lane, 6)
            self.text(left + width / 2, 90, "lane-words", words, "middle")

    def svg(self, name: str, label: str) -> str:
        """The whole slide."""
        return ('<svg id="%s" viewBox="0 0 1920 1080" role="img" aria-label="%s">\n%s\n</svg>'
                % (name, escape(label), "\n".join(self.under + self.parts)))


def overview(order: str) -> Slide:
    """From the dropped video to the 3D scene; the part of one shot is folded up."""
    slide = Slide(order)
    slide.frame("From a video to a 3D scene", "21 Workflows: 12 hosted, 9 on this laptop")
    slide.parts.append('<circle cx="250" cy="134" r="13" class="start"/>')
    slide.text(276, 140, "words", "video dropped in")
    cuts = slide.activity(LAPTOP_RIGHT, 108, 54, LAPTOP, "Cut the video into shots", (),
                          ("video-to-shots",), seconds=slide.of("video-to-shots"))
    slide.line((418, 134), (cuts.left, 134))

    # ---- each shot
    normal = order == "normal"
    row, gap = 60, (23 if order == "early" else 16)
    region_top, sheets_top = 172, 182
    slide.text(48, region_top + 27, "region-words", "Each shot, all at once")
    slide.text(48, region_top + 50, "words", ANGLES[order])
    slide.parts.append('<a href="#inside"><rect x="48" y="%g" width="330" height="32" rx="6" '
                       'class="link"/><text x="62" y="%g" class="link-words">Open: inside one shot, '
                       '13 Workflows</text></a>' % (region_top + 62, region_top + 84))
    sheets = slide.activity(HOSTED_LEFT, sheets_top, 50, HOSTED, "Contact sheets of the shot",
                            ("small numbered pictures, in time order",),
                            seconds=slide.of("kick3d-sheets"))
    slide.line((cuts.centre, cuts.bottom), (cuts.centre, sheets.middle), (sheets.left, sheets.middle))
    fork = slide.bar(1100, sheets.bottom + gap, 660)
    slide.line((sheets.centre, sheets.bottom), (sheets.centre, fork.top))
    second = fork.bottom + gap
    label_words = ("about this shot alone; no: dropped" if order == "per_shot"
                   else "once, about all shots together",)
    label = slide.activity(HOSTED_RIGHT, second, row, HOSTED, "Is the kick in this shot?",
                           label_words, tag="Gemini", seconds=slide.of("kick3d-pick"))
    contact_title = ("Roughly when is the kick?" if normal
                     else "Which frame does foot meet ball?")
    contact = slide.activity(
        HOSTED_LEFT, second, row, HOSTED, contact_title,
        ("names one of 36 pictures",) if normal else ("roughly, then exactly",), tag="Gemini",
        seconds=slide.of("kick3d-contact") if normal else in_seconds(
            SECONDS[order]["kick3d-contact"] + SECONDS[order]["kick3d-contact-exact"]))
    slide.line((sheets.centre, fork.bottom), (sheets.centre, contact.top))
    slide.line((label.centre, fork.bottom), (label.centre, label.top))
    third = contact.bottom + gap
    if normal:
        join = slide.bar(1100, third, 660)
        slide.line((contact.centre, contact.bottom), (contact.centre, join.top))
        slide.line((label.centre, label.bottom), (label.centre, join.top))
        exact = slide.activity(HOSTED_LEFT, join.bottom + gap, row, HOSTED,
                               "Which frame does foot meet ball?",
                               ("three questions; picked shots only",), tag="Gemini",
                               seconds=slide.of("kick3d-contact-exact"))
        slide.line((contact.centre, join.bottom), (contact.centre, exact.top))
        contact, third = exact, exact.bottom + gap
    if order == "per_shot":
        fork = slide.bar(690, third, 990)
        slide.line((contact.centre, contact.bottom), (contact.centre, fork.top))
        third = fork.bottom + gap
    camera_top = third if order == "per_shot" else contact.top
    camera = slide.activity(LAPTOP_RIGHT, camera_top, row, LAPTOP, "Where is the camera?",
                            ("from the painted lines of the pitch",),
                            seconds=slide.of("contact-to-camera"))
    join_top = camera.bottom + gap
    through_top = join_top + 8 + gap
    joints = slide.activity(HOSTED_RIGHT, third if order == "per_shot" else through_top, row, HOSTED,
                            "Where are his joints?", ("in the contact picture",), tag="RF-DETR pose",
                            seconds=slide.of("kick3d-picture"))
    through = slide.activity(HOSTED_LEFT, through_top, row, HOSTED, "His joints through the kick",
                             ("needs the camera",), tag="RF-DETR pose")
    if order == "per_shot":
        slide.line((camera.centre, fork.bottom), (camera.centre, camera.top))
        slide.line((joints.centre, fork.bottom), (joints.centre, joints.top))
        split = slide.bar(938, camera.top + 6, 8, join_top - camera.top + 6)
        slide.line((camera.right, camera.middle), (split.left, camera.middle))
    else:
        slide.line((contact.left, contact.middle), (camera.right, camera.middle))
        split = slide.bar(560, join_top, 300)
        slide.line((camera.centre, camera.bottom), (camera.centre, split.top))
        slide.line((split.right, split.middle), (joints.centre, split.middle),
                   (joints.centre, joints.top))
    slide.line((split.centre, split.bottom), (split.centre, through.middle),
               (through.left, through.middle))
    region_bottom = through.bottom + 10
    after = region_bottom + 10
    if order == "per_shot":
        ready = slide.bar(1470, join_top, 414)
        slide.line((split.right, join_top + 4), (ready.left, join_top + 4))
        slide.line((joints.centre, joints.bottom), (joints.centre, ready.top))
        slide.line((label.right, label.middle), (CORRIDOR, label.middle), (CORRIDOR, ready.top))
    region_right = 1888
    if order == "per_shot":
        slide.under.append('<rect x="32" y="%g" width="%g" height="%g" rx="14" class="region"/>' % (
            region_top, region_right - 32, region_bottom - region_top))
    else:
        # the labels are asked for once, outside
        inner, low = 1436, label.bottom + (4 if normal else 8)
        slide.under.append('<path d="M46 %gH%gV%gH%gV%gH46a14 14 0 0 1 -14 -14V%ga14 14 0 0 1 14 -14z" '
                           'class="region"/>' % (region_top, inner, low, region_right, region_bottom,
                                                 region_top + 14))

    # ---- all angles together
    if normal:
        ready = slide.bar(1100, after, 660)
        slide.line((through.centre, through.bottom), (through.centre, ready.top))
        slide.line((joints.centre, joints.bottom), (joints.centre, ready.top))
        motion_top = ready.bottom + gap
    else:
        fork = slide.bar(1470, after, 414)
        if order == "early":
            slide.line((label.right, label.middle), (CORRIDOR, label.middle), (CORRIDOR, fork.top))
            slide.line((joints.centre, joints.bottom), (joints.centre, fork.top))
        else:
            slide.line((joints.centre, ready.bottom), (joints.centre, fork.top))
        together = slide.bar(1100, after, 190)
        slide.line((through.centre, through.bottom), (through.centre, together.top))
        slide.line((fork.left, after + 4), (together.right, after + 4))
        ready, motion_top = fork, fork.bottom + gap
    motion = slide.activity(HOSTED_LEFT, motion_top, 54, HOSTED, "3D motion through the kick", (),
                            ("kick3d-motion-further",), seconds=slide.of("kick3d-motion-further"))
    body = slide.activity(HOSTED_RIGHT, motion_top, 54, HOSTED, "3D body at contact", (),
                          ("kick3d-body",), seconds=slide.of("kick3d-body"))
    slide.line((motion.centre, ready.bottom), (motion.centre, motion.top))
    slide.line((body.centre, ready.bottom), (body.centre, body.top))
    fork = slide.bar(240, motion.bottom + gap, 980)
    slide.line((motion.centre, motion.bottom), (motion.centre, fork.top))
    solver = slide.activity(LAPTOP_LEFT, fork.bottom + gap, 54, LAPTOP, "Body solver",
                            ("local code: one body, fixed limb lengths",), seconds="1 s")
    crops = slide.activity((600, 320), fork.bottom + gap + 3, 48, LAPTOP, "cuts out where to look", (),
                           ("ball-crops",), light=True, seconds=slide.of("ball-crops"))
    ball = slide.activity(HOSTED_WIDE, fork.bottom + gap, 54, HOSTED, "Where is the ball, how fast?",
                          (), ("kick3d-ball-looks", "kick3d-ball", "kick3d-ball-streaks"),
                          seconds=slide.of("ball"))
    slide.text(1530, ball.top + 45, "words", "streaks: up to 2 more rounds")
    slide.line((solver.centre, fork.bottom), (solver.centre, solver.top))
    slide.line((crops.centre, fork.bottom), (crops.centre, crops.top))
    slide.line((crops.right, ball.middle), (ball.left, ball.middle))
    join = slide.bar(1100, ball.bottom + gap, 784)
    slide.line((1250, ball.bottom), (1250, join.top))
    slide.line((body.right, body.middle), (CORRIDOR, body.middle), (CORRIDOR, join.top))
    combine = slide.activity(HOSTED_LEFT, join.bottom + gap, 54, HOSTED, "The kick on one clock", (),
                             ("kick3d-combine",), seconds=slide.of("kick3d-combine"))
    slide.line((combine.centre, join.bottom), (combine.centre, combine.top))

    # ---- the whole move
    strip_top = 850
    joined = slide.bar(160, strip_top - 20, 1060)
    slide.line((solver.centre, solver.bottom), (solver.centre, joined.top))
    slide.line((combine.centre, combine.bottom), (combine.centre, joined.top))
    whole_move(slide, strip_top, joined)
    if order == "per_shot":
        remark(slide, 48, 392, ("Shown before the end", "From two finished angles on, the body, motion",
                                "and ball so far are worked out and drawn."))
    elif order == "early":
        remark(slide, 48, 330, ("Shown before the end", "From three finished angles on, a first 3D body",
                                "is worked out and drawn, if it is sure enough."))
    slide.text(24, 1058, "foot", "Order: %s. Seconds: typical (the middle call), Serie A clip, %s; "
               "the ball: all its calls. Whole move: one run. Thin boxes only cut pictures or turn "
               "them into numbers." % (ORDER_IN_WORDS[order], MEASURED_ON[order]))
    return slide


def remark(slide: Slide, left: float, top: float, lines: tuple[str, ...]) -> None:
    """A note beside the diagram; its first line is the heading."""
    slide.rectangle(left, top, 4, 24 * len(lines) + 2, "remark-rule", 2)
    for number, words in enumerate(lines):
        slide.text(left + 16, top + 19 + 24 * number, "words" if number else "remark-title", words)


def whole_move(slide: Slide, top: float, before: Box) -> None:
    """pipeline/whole_move/run.py: its steps one after another, in two rows."""
    slide.under.append('<rect x="32" y="%g" width="1856" height="166" rx="14" class="strip"/>' % top)
    slide.text(330, top + 23, "strip-title", "Whole move: pass, touch, shot")
    slide.text(600, top + 23, "words",
               "one step after another; inside most steps, the angles side by side")
    first, second, height = top + 34, top + 106, 52
    code = "local code"
    steps = (
        ((48, 270), first, LAPTOP, "Camera, every frame", code, "25 s"),
        ((350, 270), first, LAPTOP, "Follow the scorer", code, "41 s"),
        ((652, 270), first, LAPTOP, "Angles on one clock", code, "1 s"),
        ((990, 270), first, HOSTED, "Follow the ball", "ball-looks Workflow again", "57 s"),
        ((1290, 270), first, HOSTED, "Find the touches", "kick3d-ball-track *", "3 s"),
        ((1590, 260), first, HOSTED, "Who touched it?", "pose model, no Workflow", "6 s"),
        ((48, 270), second, LAPTOP, "Follow the passer", code, "52 s"),
        ((350, 270), second, LAPTOP, "3D body of each man", code, "22 s"),
        ((652, 270), second, LAPTOP, "Write, check the scene", code, "1 s"),
    )
    boxes = []
    for place, step_top, lane, title, words, seconds in steps:
        boxes.append(slide.activity(place, step_top, height, lane, title, (words,), light=True,
                                    seconds=seconds))
    slide.line((boxes[0].centre, before.bottom), (boxes[0].centre, boxes[0].top))
    for number in (0, 1, 2, 3, 4, 6, 7):
        slide.line((boxes[number].right, boxes[number].middle),
                   (boxes[number + 1].left, boxes[number].middle))
    between = first + height + 10
    slide.line((boxes[5].centre, boxes[5].bottom), (boxes[5].centre, between),
               (boxes[6].centre, between), (boxes[6].centre, boxes[6].top))
    end = second + height / 2
    slide.line((boxes[8].right, end), (1008, end))
    slide.parts.append('<circle cx="1024" cy="%g" r="14" class="end-ring"/>'
                       '<circle cx="1024" cy="%g" r="8" class="start"/>' % (end, end))
    slide.text(1050, end + 8, "end-words", "3D scene")
    slide.text(1290, end + 6, "words", "* a hosted Workflow of its own, not one of the 21")


def group(slide: Slide, corners: tuple[tuple[float, float], ...], question: str, purpose: str,
          at: tuple[float, float]) -> None:
    """The ground behind the steps that answer one question."""
    slide.under.append('<path d="M%sZ" class="group"/>' % "L".join("%g %g" % corner
                                                                   for corner in corners))
    x, y = at
    slide.text(x, y, "question", question)
    if purpose:
        slide.text(x + 12.3 * len(question) + 14, y, "purpose", purpose)


def box_corners(left: float, top: float, right: float, bottom: float) -> tuple:
    """The corners of a plain box."""
    return (left, top), (right, top), (right, bottom), (left, bottom)


def inside(order: str) -> Slide:
    """The part of one shot."""
    slide = Slide(order)
    normal, per_shot = order == "normal", order == "per_shot"
    slide.frame("Inside one shot", "13 of the 21 Workflows: 6 hosted, 7 on this laptop")
    slide.parts.append('<a href="#overview"><rect x="420" y="16" width="190" height="34" rx="6" '
                       'class="link"/><text x="436" y="39" class="link-words">Back to overview'
                       '</text></a>')
    slide.text(48, 126, "region-words", "Each shot, all at once")
    slide.text(290, 126, "words", ANGLES[order])

    # ---- is the kick in this shot?
    group(slide, box_corners(40, 136, 1862, 246), "Is the kick in this shot?",
          "Shots of anything else are dropped.", (56, 162))
    frames = slide.activity(LAPTOP_RIGHT, 176, 56, LAPTOP, "takes pictures from the shot", (),
                            ("sheet-frames",), light=True, seconds=slide.of("sheet-frames"))
    sheets = slide.activity(HOSTED_LEFT, 167, 74, HOSTED, "Contact sheets",
                            ("one of 6 pictures, one of 36",), ("kick3d-sheets",),
                            seconds=slide.of("kick3d-sheets"))
    label = slide.activity(HOSTED_RIGHT, 142, 98, HOSTED, "Label the shot",
                           (("What happens in these 6 pictures?", "not the kick: the shot is dropped")
                            if per_shot else
                            ("Asked once, about all shots, when", "every sheet is in.")),
                           ("kick3d-pick",), tag="Gemini", seconds=slide.of("kick3d-pick"))
    slide.line((800, 106), (800, frames.top))
    slide.line((frames.right, frames.middle), (sheets.left, frames.middle))
    fork = slide.bar(1428, 172, 8, 62)
    slide.line((sheets.right, 203), (fork.left, 203))
    slide.line((fork.right, 190), (label.left, 190))

    # ---- which frame?
    rough_top = 292
    notch = 394
    if per_shot:
        corners = box_corners(40, 254, 1862, 510)
    else:
        corners = ((40, 254), (1862, 254), (1862, 510), (972, 510), (972, notch), (40, notch))
    group(slide, corners, "Which frame does the foot meet the ball?",
          "Closer in steps: the whole shot, then 2.8 seconds, then 24 frames in a row.", (56, 280))
    rough = slide.activity(HOSTED_LEFT, rough_top, 94, HOSTED, "Rough contact",
                           ("Which of 36 pictures, spread over the", "shot, is nearest the strike?"),
                           ("kick3d-contact",), tag="Gemini", seconds=slide.of("kick3d-contact"))
    slide.line((fork.right, 218), (1452, 218), (1452, 268), (1340, 268),
               (1340, rough.top))
    around = slide.activity(LAPTOP_RIGHT, 304, 74, LAPTOP, "cuts out every frame around it",
                            ("from 2.2 s before to 0.6 s after",), ("contact-frames",), light=True,
                            seconds=slide.of("contact-frames"))
    if normal:
        gate = slide.bar(946, 304, 8, 92)
        slide.line((rough.left, around.middle), (gate.right, around.middle))
        slide.line((gate.left, around.middle), (around.right, around.middle))
        slide.line((label.centre, label.bottom), (label.centre, 392), (gate.right, 392))
    else:
        slide.line((rough.left, around.middle), (around.right, around.middle))
    exact = slide.activity(HOSTED_WIDE, 398, 104, HOSTED, "Exact contact: three questions, each closer",
                           ("1  Six frames across those 2.8 s: where is the kicker?",
                            "2  24 frames spread over them, cropped on him: which one is the strike?",
                            "3  The 24 consecutive frames around that one: which one exactly?"),
                           tag="Gemini", seconds=slide.of("kick3d-contact-exact"))
    slide.text(exact.right - 100, exact.top + 91, "name", "kick3d-contact-exact", "end")
    slide.names.append("kick3d-contact-exact")
    enter = 444 if per_shot else 416
    slide.line((880, around.bottom), (880, enter), (exact.left, enter))

    # ---- where is the camera, where are his joints?
    if per_shot:
        fork = slide.bar(250, 526, 1080)
        slide.line((1195, exact.bottom), (1195, fork.top))
        camera_top, camera_group = 590, box_corners(40, 546, 484, 694)
        camera_heading = (56, 572)
    else:
        camera_top, camera_group = 430, box_corners(40, 402, 484, 528)
        camera_heading = (56, 422)
    slide.text(1862, 541, "zero", "The contact frame is time zero for every angle, so it comes first.",
               "end")
    group(slide, camera_group, "Where is the camera?", "", camera_heading)
    camera = slide.activity(LAPTOP_LEFT, camera_top, 94, LAPTOP,
                            "Solve the camera",
                            ("two networks find the painted pitch", "lines, a solver places the camera"),
                            ("contact-to-camera",), seconds=slide.of("contact-to-camera"))
    group(slide, box_corners(494, 546, 1862, 694), "Where are his joints?",
          "In the contact picture, for the 3D body of that instant.", (510, 572))
    picture = slide.activity(HOSTED_LEFT, 590, 94, HOSTED, "Joints at contact",
                             ("our fine-tuned pose model,", "and the ball in that picture"),
                             ("kick3d-picture",), tag="RF-DETR pose",
                             seconds=slide.of("kick3d-picture"))
    toes = slide.activity((520, 400), 600, 74, LAPTOP, "adds the tips of his boots",
                          ("ViTPose, on the laptop",), ("contact-toes",), light=True,
                          seconds=slide.of("contact-toes"))
    slide.line((picture.left, toes.middle), (toes.right, toes.middle))
    if per_shot:
        slide.line((370, fork.bottom), (370, camera.top))
        slide.line((1300, fork.bottom), (1300, picture.top))
    else:
        slide.line((1195, exact.bottom), (1195, 514), (camera.right, 514))
        fork = slide.bar(200, 534, 1130, 7)
        slide.line((camera.centre, camera.bottom), (camera.centre, fork.top))
        slide.line((1300, fork.bottom), (1300, picture.top))

    # ---- through the kick
    group(slide, box_corners(40, 728, 1862, 952 if not normal else 852), "His joints through the kick",
          "In every picture around contact, for the 3D motion. Needs the camera.", (56, 754))
    follow = slide.activity(LAPTOP_LEFT, 768, 74, LAPTOP, "camera of every picture around it",
                            ("the background is followed",), ("follow-camera",), light=True,
                            seconds=slide.of("follow-camera"))
    crops = slide.activity(LAPTOP_RIGHT, 768, 74, LAPTOP, "cuts him out, ring by ring",
                           ("outwards from contact",), ("kicker-crops",), light=True,
                           seconds=slide.of("kicker-crops"))
    moving = slide.activity(HOSTED_LEFT, 768, 74, HOSTED, "Joints in each picture",
                            ("each ring tells where to cut next",), ("kick3d-motion-joints",),
                            tag="RF-DETR pose", seconds=slide.of("kick3d-motion-joints"))
    if per_shot:
        fork = slide.bar(320, 698, 150, 7)
        slide.line((395, camera.bottom), (395, fork.top))
    slide.line((370, fork.bottom), (370, follow.top))
    slide.line((follow.right, follow.middle), (crops.left, follow.middle))
    slide.line((crops.right, 792), (moving.left, 792))
    slide.line((moving.left, 820), (crops.right, 820))
    numbers = slide.activity(LAPTOP_RIGHT, 874, 74, LAPTOP, "puts the angle into numbers",
                             ("cameras, clock, joints, toes",), ("view-to-numbers",), light=True,
                             seconds=slide.of("view-to-numbers"))
    if normal:
        end = slide.bar(1100, 866, 784)
        slide.line((moving.centre, moving.bottom), (moving.centre, end.top))
        slide.line((toes.centre, toes.bottom), (toes.centre, 712), (CORRIDOR, 712), (CORRIDOR, end.top))
        slide.line((moving.centre, end.bottom), (moving.centre, numbers.middle),
                   (numbers.right, numbers.middle))
        slide.line((1660, end.bottom), (1660, 976))
        slide.line((numbers.centre, numbers.bottom), (numbers.centre, 976))
    else:
        slide.line((moving.centre, moving.bottom), (moving.centre, numbers.middle),
                   (numbers.right, numbers.middle))
        end = slide.bar(1470, 700, 414, 18)
        slide.line((toes.centre, toes.bottom), (toes.centre, 703), (end.left, 703))
        slide.line((label.right, label.middle), (CORRIDOR, label.middle), (CORRIDOR, end.top))
        if per_shot:
            slide.line((440, fork.bottom), (440, 716), (end.left, 716))
        slide.line((1700, end.bottom), (1700, 976))
        slide.line((numbers.centre, numbers.bottom), (numbers.centre, 976))
    bottom = 857 if normal else 958
    if per_shot:
        slide.under.append('<rect x="32" y="104" width="1856" height="%g" rx="14" class="region"/>'
                           % (bottom - 104))
    else:
        slide.under.append('<path d="M46 104H1446V250H1888V%gH46a14 14 0 0 1 -14 -14V118a14 14 0 0 1 '
                           '14 -14z" class="region"/>' % bottom)
    slide.text(numbers.centre, 998, "exit", "to the 3D motion, when every angle is in", "middle")
    slide.text(1690, 998, "exit", "to the 3D body, when every angle is in", "middle")
    slide.text(24, 1058, "foot", "Order: %s. Seconds: typical (the middle call), Serie A clip, %s. "
               "Many shots side by side: at most 8 local steps%s at a time." % (
                   ORDER_IN_WORDS[order], MEASURED_ON[order],
                   ", 8 cameras and 48 hosted requests" if per_shot else " and 64 requests in all"))
    return slide


STYLE = """
/* The palette and type of the demo page's new look (app/explorer/show.css). A slide is one drawing, 1920 by
   1080, that fits any window. #inside in the address shows the second slide. */
:root { --bg: #131517; --lane: #1e2225; --line: #5a6268; --ink: #f7f6f2; --dim: #cfd3d5; --accent: #8033eb;
  --accent-soft: #bd97ff; --yellow: #f5c518;
  --display: "Barlow Condensed", "Arial Narrow", "Roboto Condensed", "Helvetica Neue", Arial, sans-serif;
  --text: Barlow, -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
html, body { margin: 0; height: 100%; overflow: hidden; background: var(--bg); }
svg { position: fixed; inset: 0; width: 100vw; height: 100vh; }
#inside, body:has(#inside:target) #overview { display: none; }
#inside:target { display: block; }
text { fill: var(--ink); font: 400 17px var(--text); }
.headline { font: 700 44px var(--display); text-transform: uppercase; }
.corner { font-size: 22px; font-weight: 650; }
.lane { fill: var(--lane); }
.lane-head-laptop { fill: #474e53; }
.lane-head-hosted { fill: var(--accent); }
.lane-words { font: 700 23px var(--display); letter-spacing: .5px; text-transform: uppercase; }
.region { fill: none; stroke: var(--yellow); stroke-width: 2.5; stroke-dasharray: 11 7; }
.region-words { fill: var(--yellow); font-size: 21px; font-weight: 700; }
.strip { fill: #26292c; stroke: var(--line); stroke-width: 1.5; }
.strip-title { font-size: 18px; font-weight: 700; }
.group { fill: #2b3034; }
.question { font-size: 22px; font-weight: 700; }
.purpose { fill: var(--dim); font-size: 18px; }
.hosted { fill: #40216e; stroke: var(--accent-soft); stroke-width: 2; }
.laptop { fill: #3b4246; stroke: var(--dim); stroke-width: 2; }
.hosted.light { fill: #2c1b47; stroke: #8a68c4; stroke-width: 1.3; }
.laptop.light { fill: #1a1d1f; stroke: #8e979c; stroke-width: 1.3; }
.title { font-size: 20px; font-weight: 700; }
.light-title { font-size: 17px; font-weight: 600; }
.words { fill: #e3e5e6; font-size: 17px; }
.name { fill: var(--ink); font: 500 16px var(--mono); }
.hosted + .name { fill: #dcc8ff; }
.time { fill: var(--yellow); font: 600 17px var(--mono); }
.tag { fill: var(--ink); }
.tag-words { fill: #131517; font-size: 16px; font-weight: 650; }
.bar { fill: var(--ink); }
.flow { fill: none; stroke: #b9c0c4; stroke-width: 2.4; }
.arrow { marker-end: url(#arrow); }
.start { fill: var(--ink); }
.end-ring { fill: none; stroke: var(--ink); stroke-width: 2.5; }
.end-words { font: 700 28px var(--display); text-transform: uppercase; }
.link { fill: none; stroke: var(--accent-soft); stroke-width: 1.5; }
.link-words { fill: #dcc8ff; font-size: 17px; font-weight: 600; }
a:hover .link, a:focus-visible .link { fill: #40216e; }
.remark-rule { fill: var(--yellow); }
.remark-title { font-size: 18px; font-weight: 700; }
.zero { fill: var(--yellow); font-size: 17px; font-weight: 650; }
.exit { font-size: 18px; font-weight: 650; }
.foot { fill: var(--dim); font-size: 17px; }
"""

PAGE = """<!DOCTYPE html>
<html lang="en">
<!-- Made by docs/tools/how_it_runs_activity.py, order %s: change that, not this. -->
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>From a video to a 3D scene: activity diagram</title>
<style>%s</style>
</head>
<body>
<svg width="0" height="0" style="width: 0; height: 0"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#b9c0c4"/></marker></defs></svg>
%s
%s
</body>
</html>
"""


def check_names(names: list[str]) -> None:
    """Stops if the Workflows drawn are not exactly those of a run, each once: 12 hosted, 9 local."""
    source = (ROOT / "pipeline/workflows_run/run.py").read_text()
    steps = dict(re.findall(r'^    "([a-z0-9-]+)": \((HOSTED|LOCAL), ', source, re.M))
    wanted = {name for name in steps if name not in ONLY_WITH_HOSTED_CUTS}
    where = [steps[name] for name in wanted]
    if sorted(names) != sorted(wanted) or (where.count("HOSTED"), where.count("LOCAL")) != (12, 9):
        sys.exit("drawn and run.py differ: %s" % sorted(set(names) ^ wanted or names))


def write_page(order: str, file: Path) -> None:
    """Writes the page of one order."""
    first, second = overview(order), inside(order)
    check_names(first.names + second.names)
    file.write_text(PAGE % (order, STYLE, first.svg("overview", "The run from video to 3D scene"),
                            second.svg("inside", "The steps for one shot")))
    print(file)


def main() -> None:
    """The command line."""
    if sys.argv[1:] == ["all"]:
        for order in SECONDS:
            write_page(order, DOCS / ("how_it_runs_activity_%s.html" % order))
        write_page(MAIN_ORDER, DOCS / "how_it_runs_activity.html")
    elif len(sys.argv) == 3 and sys.argv[1] in SECONDS:
        write_page(sys.argv[1], Path(sys.argv[2]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
