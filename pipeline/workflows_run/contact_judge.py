"""The judge of the contact step: what it is shown, how its answer is read, and what follows from it.

Nothing here asks anybody or reads a picture: run.py makes the requests (`KickChain.judge_contacts`)
and blocks_local.py draws the sheet. Only with KICK3D_CONTACT_JUDGE=1.

Words used here:
  contact   kick3d-contact-exact's answer about one shot: {frame, confidence, kicker_box, why, ...}
  verdict   the judge's answer about one contact: {event, timing, number_at_contact, player, feedback}
  row       one contact on the judge's sheet: its frame in the middle, a few either side
  candidates  the contacts of one shot that come into question, the likeliest first. The first one is
            its contact unless the judge chooses another.
"""
import math
import threading
import time
import traceback
from collections.abc import Callable, Collection, Iterable
from concurrent.futures import Future
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import Any

ShotNumber = int
Contact = dict[str, Any]
Verdict = dict[str, Any]
Row = dict[str, Any]
Correction = dict[str, Any]

# ---- the sheet
PICTURES_EACH_SIDE = 3  # of the chosen frame
SECONDS_BETWEEN_PICTURES = 0.2
OVERVIEW_PICTURES = 12  # of the whole shot, below its row
# On one sheet. Asked three times about 13 views of one clip, the judge called 10 of 12 right contacts
# wrong on one sheet of 13 rows, and 1 of them on two sheets of 6 and 7: it saw each too small.
MOST_ROWS = 8
ROWS_BESIDE = 3  # of contacts that are right, at least, on a sheet of a later request
ROWS_ON_EVERY_SHEET = 2  # of the first one, so that the verdicts of all are about one contact

# ---- candidates
SECONDS_APART = 0.6  # two rough frames nearer than this are one moment: the exact step looks that far
SECONDS_OF_ONE_CONTACT = 0.2  # two exact frames this near are one contact
# The part of the frame that is shown, 16:9, round the kicker: so many of his heights high.
HEIGHTS_OF_KICKER_SHOWN = 2.5
LEAST_PART_SHOWN, MOST_PART_SHOWN = 0.35, 0.8  # of the frame's width
BOX_UNITS = 1000  # a kicker's box is [top, left, bottom, right] in thousandths of the picture

# ---- the verdict
SCORING_CONTACT, CANNOT_TELL, NO_CONTACT = "scoring_contact", "cannot_tell", "no_contact"
EVENTS = (SCORING_CONTACT, "assist", "other_touch", NO_CONTACT, CANNOT_TELL)
TIMINGS = ("early", "on_time", "late", CANNOT_TELL)
LETTERS_OF_FEEDBACK = 400
IN_WORDS = {"assist": "a pass or a cross before the scoring contact",
            "other_touch": "another touch, not the scoring contact",
            NO_CONTACT: "nobody touches the ball in the chosen frame"}

FEWEST_CONTACTS = 3  # before the judge starts without those that are late

FEWEST_VIEWS = 2  # for anything in 3D
REQUEST_FAILED = "request_failed"  # an outcome, and the field of a verdict or contact
TOO_FEW_VIEWS = "the views do not show the same contact: fewer than %d are left" % FEWEST_VIEWS


def different_moments(frames: list[int], pictures_per_second: float, seconds: float) -> list[int]:
    """The places in the list of the frames that are further than this from every one before them."""
    kept: list[int] = []
    for place, frame in enumerate(frames):
        if all(abs(frame - frames[other]) > seconds * pictures_per_second for other in kept):
            kept.append(place)
    return kept


def plan_row(contact: Contact, shot_range: list[Any], pictures_per_second: float) -> Row:
    """What one row of the sheet shows.

    frames: the frame numbers from left to right, None where the shot has no such frame; the middle
    one is the contact. window: [left, top, width, height] of what is shown, and box: the kicker's,
    [left, top, right, bottom]; both as parts of the frame, 0 to 1. overview: frames over the whole
    shot, evenly spaced, the contact in the place of the nearest.
    """
    step = max(1, round(SECONDS_BETWEEN_PICTURES * pictures_per_second))
    wanted = [contact["frame"] + place * step
              for place in range(-PICTURES_EACH_SIDE, PICTURES_EACH_SIDE + 1)]
    frames = [frame if shot_range[0] <= frame <= shot_range[1] else None for frame in wanted]
    top, left, bottom, right = (edge / BOX_UNITS for edge in contact["kicker_box"])
    # the frame and what is shown of it are both 16:9, so one part serves for width and height
    part = min(max(HEIGHTS_OF_KICKER_SHOWN * (bottom - top), right - left, LEAST_PART_SHOWN),
               MOST_PART_SHOWN)
    corner = [min(max(middle - part / 2, 0), 1 - part)
              for middle in ((left + right) / 2, (top + bottom) / 2)]
    return dict(frames=frames, window=[*corner, part, part], box=[left, top, right, bottom],
                overview=plan_overview(contact["frame"], shot_range))


def plan_overview(contact_frame: int, shot_range: list[Any]) -> list[int]:
    """OVERVIEW_PICTURES frames over the whole shot, in order; the contact is one of them."""
    first, last = shot_range[:2]
    spacing = (last + 1 - first) / OVERVIEW_PICTURES
    frames = [first + int((place + 0.5) * spacing) for place in range(OVERVIEW_PICTURES)]
    place_of_contact = min(max(int((contact_frame - first) / spacing), 0), OVERVIEW_PICTURES - 1)
    frames[place_of_contact] = contact_frame
    return frames


def read_verdicts(said_rows: list[Any], count: int) -> list[Verdict]:
    """One verdict for each of `count` rows of the sheet. Where the judge says nothing that can be
    read about a row, it cannot tell."""
    numbered = {row["row"]: row for row in said_rows
                if isinstance(row, dict) and type(row.get("row")) is int}
    return [_read_verdict(numbered.get(number)) for number in range(1, count + 1)]


def _read_verdict(said: dict[str, Any] | None) -> Verdict:
    """One row of the judge's answer, with every value one that is known."""
    if said is None or said.get("event") not in EVENTS:
        return unknown_verdict()
    number, player = said.get("number_at_contact"), said.get("player")
    return dict(
        event=said["event"],
        timing=said.get("timing") if said.get("timing") in TIMINGS else CANNOT_TELL,
        number_at_contact=(number if type(number) is int and abs(number) <= PICTURES_EACH_SIDE
                           else None),
        player=player if isinstance(player, str) else None,
        feedback=" ".join(str(said.get("feedback") or "").split())[:LETTERS_OF_FEEDBACK])


def unknown_verdict() -> Verdict:
    """The verdict where there is no answer."""
    return dict(event=CANNOT_TELL, timing=CANNOT_TELL, number_at_contact=None, player=None, feedback="")


def failed_request() -> Verdict:
    """The verdict where the request failed: nobody looked, so nothing is wrong."""
    return dict(unknown_verdict(), request_failed=True)


def has_failed(answer: Verdict | Contact | None) -> bool:
    """Whether this verdict or contact stands for a request that failed."""
    return bool(answer and answer.get("request_failed"))


def all_same(answers: list[bool | None]) -> bool | None:
    """Whether the contacts are the same by all these answers: None if one of them cannot tell."""
    return False if False in answers else None if None in answers else True


def is_wrong(verdict: Verdict) -> bool:
    """Whether the contact is asked for again: the chosen frame is of another event.

    One the judge cannot tell about stays. Nor does its word on the timing move a frame: it sees a
    picture every SECONDS_BETWEEN_PICTURES. That is only written down.
    """
    return verdict["event"] not in (SCORING_CONTACT, CANNOT_TELL)


def feedback_sentence(verdict: Verdict) -> str:
    """What is put behind a prompt when the contact is asked for again."""
    return "A first answer was judged wrong: %s" % (verdict["feedback"] or IN_WORDS[verdict["event"]])


def plan_sheets(rows_by_shot: dict[ShotNumber, int], beside: list[ShotNumber]
                ) -> list[list[ShotNumber]]:
    """Which shots go on which sheet, so that no sheet has more than MOST_ROWS rows; all rows of a
    shot stay together. beside: shots with one right contact each, to fill every sheet with."""
    room = MOST_ROWS - min(len(beside), ROWS_BESIDE)
    count = math.ceil(sum(rows_by_shot.values()) / room)
    while True:  # dealt out in turn, so that each sheet has shots from the whole clip
        sheets = [sorted(rows_by_shot)[place::count] for place in range(count)]
        used = [sum(rows_by_shot[shot] for shot in sheet) for sheet in sheets]
        if max(used) <= room or count >= len(rows_by_shot):
            return [sorted(sheet + beside[:max(MOST_ROWS - rows, 0)])
                    for sheet, rows in zip(sheets, used)]
        count += 1


def is_one_sheet(rows: int, count_of_right: int) -> bool:
    """Whether so many rows fit on one sheet with those right contacts that stand on every sheet."""
    return rows <= MOST_ROWS - min(count_of_right, ROWS_BESIDE)


def surest(verdicts: dict[ShotNumber, list[Verdict]]) -> dict[ShotNumber, int]:
    """The shots of a sheet whose contact is right beyond doubt, at most ROWS_ON_EVERY_SHEET, and
    which of their candidates it is. Those that are also on time come first."""
    right = {shot: choose(said) for shot, said in verdicts.items()
             if any(verdict["event"] == SCORING_CONTACT for verdict in said)}
    in_order = sorted(right, key=lambda shot: verdicts[shot][right[shot]]["timing"] != "on_time")
    return {shot: right[shot] for shot in in_order[:ROWS_ON_EVERY_SHEET]}


def choose(verdicts: list[Verdict]) -> int | None:
    """Which candidate of a shot is its contact, by what the judge says of each: the first that shows
    the scoring contact, else the first of all if the judge cannot tell, else none."""
    for place, verdict in enumerate(verdicts):
        if verdict["event"] == SCORING_CONTACT:
            return place
    return None if is_wrong(verdicts[0]) else 0


def decide_between(candidates: dict[ShotNumber, list[Contact]],
                   verdicts: dict[ShotNumber, list[Verdict]], second: dict[ShotNumber, Contact],
                   second_verdicts: dict[ShotNumber, Verdict]
                   ) -> tuple[dict[ShotNumber, Contact], list[Correction]]:
    """As `decide`, with more than one contact a shot to choose from. Each correction also says what
    the `candidates` were and which was chosen, counted from 1; None after a new search or a drop."""
    chosen = {shot: choose(said) for shot, said in verdicts.items()}
    contacts, corrections = decide({shot: some[0] for shot, some in candidates.items()},
                                   {shot: said[0] for shot, said in verdicts.items()},
                                   second, second_verdicts,
                                   {shot for shot, said in verdicts.items()
                                    if any(map(has_failed, said))})
    for row in corrections:
        shot = row["shot"]
        place, others = chosen[shot], candidates[shot]
        if place:
            contacts[shot] = others[place]
            row.update(outcome="another_candidate", kept_frame=others[place]["frame"], reason=None)
        elif row["outcome"] == REQUEST_FAILED:
            place = 0
        row["chosen_candidate"] = None if place is None else place + 1
        row["candidates"] = [
            dict(frame=contact["frame"], coarse=contact.get("coarse"), shows=contact.get("shows"),
                 event=verdict["event"] if verdict else None)  # None: the judge did not see it
            for contact, verdict in zip_longest(others, verdicts[shot])]
    return contacts, corrections


def decide(first: dict[ShotNumber, Contact], first_verdicts: dict[ShotNumber, Verdict],
           second: dict[ShotNumber, Contact], second_verdicts: dict[ShotNumber, Verdict],
           not_all_seen: Collection[ShotNumber] = ()
           ) -> tuple[dict[ShotNumber, Contact], list[Correction]]:
    """The contact of each judged shot, and what happened to it.

    first: contacts with a frame, all judged. second: the new answers for the wrong ones, those with
    a frame judged too. A wrong one is replaced if its new answer is now the scoring contact, else
    dropped: its contact then has no frame and says why. Also if too few views are left then.

    A request that failed drops nothing: the first contact stays, and the correction says so.
    not_all_seen: shots of which the judge did not see every candidate, because a request failed.
    """
    contacts, corrections = {}, {}
    for shot, contact in first.items():
        verdict, redone = first_verdicts[shot], second.get(shot)
        new_verdict = second_verdicts.get(shot)
        row = corrections[shot] = dict(
            shot=shot, first_frame=contact["frame"], first_verdict=verdict,
            second_frame=redone and redone["frame"], second_verdict=new_verdict,
            outcome="kept", kept_frame=contact["frame"], reason=None)
        contacts[shot] = contact
        if not is_wrong(verdict):
            if has_failed(verdict):
                row.update(outcome=REQUEST_FAILED, reason="not judged: the request failed")
            continue
        if new_verdict and new_verdict["event"] == SCORING_CONTACT:
            contacts[shot] = redone
            row.update(outcome="fixed", kept_frame=redone["frame"])
            continue
        if shot in not_all_seen or has_failed(redone) or has_failed(new_verdict):
            row.update(outcome=REQUEST_FAILED, reason="kept as first found, though it was judged "
                       "wrong: a request to look again failed")
            continue
        row.update(outcome="dropped", kept_frame=None,
                   reason=why_dropped(verdict, redone, new_verdict))
        contacts[shot] = no_contact(row["reason"])
    return contacts, [corrections[shot] for shot in sorted(corrections)]


def why_dropped(verdict: Verdict, redone: Contact | None, new_verdict: Verdict | None) -> str:
    """The reason a view is left out, for the page."""
    asked_again = (new_verdict["event"].replace("_", " ") if new_verdict else
                   (redone or {}).get("why") or "no contact found")
    return "left out: not the scoring contact (%s); asked again: %s" % (
        verdict["event"].replace("_", " "), asked_again)


def no_contact(why: str) -> Contact:
    """The answer about a shot without a contact."""
    return dict(frame=None, confidence=None, kicker_box=None, why=why)


def why_too_few(contacts: dict[ShotNumber, Contact], corrections: list[Correction]) -> str | None:
    """Why there can be no 3D after the judge dropped views; None if enough are left or none was
    dropped."""
    left = sum(contact["frame"] is not None for contact in contacts.values())
    has_dropped = any(row["outcome"] == "dropped" for row in corrections)
    return TOO_FEW_VIEWS if has_dropped and left < FEWEST_VIEWS else None


@dataclass
class JudgedSoFar:
    """What all passes of the judge found.

    contacts: as the shots came; judged: what counts of those with a frame; right: those of them that
    show the scoring contact; same: of each pass, whether all its rows do.
    """
    passes: int = 0
    contacts: dict[ShotNumber, Contact] = field(default_factory=dict)
    judged: dict[ShotNumber, Contact] = field(default_factory=dict)
    right: dict[ShotNumber, Contact] = field(default_factory=dict)
    corrections: list[Correction] = field(default_factory=list)
    same: list[bool | None] = field(default_factory=list)
    seconds: float = 0

    def add(self, judged: dict[ShotNumber, Contact], corrections: list[Correction],
            same: bool | None, seconds: float) -> None:
        """One more pass."""
        self.judged.update(judged)
        self.corrections = sorted(self.corrections + corrections, key=lambda row: row["shot"])
        self.same.append(same)
        self.seconds += seconds
        for row in corrections:
            if (row["outcome"] in ("another_candidate", "fixed")
                    or row["outcome"] == "kept" and row["first_verdict"]["event"] == SCORING_CONTACT):
                self.right[row["shot"]] = judged[row["shot"]]


class WaitingForJudge:
    """Holds the picked shots after their contact until they were judged.

    The judge compares the shots, so it waits for all of them, but not for ever: if FEWEST_CONTACTS
    are in and no other label or contact comes for some seconds, it starts with those. What comes
    later is judged in a pass of its own, beside the right ones. A shot that is not picked is let go
    at once. If judging fails, the contacts stay as they were.
    """

    def __init__(self, shots: Iterable[ShotNumber],
                 judge: Callable[[dict[ShotNumber, Contact]], dict[ShotNumber, Contact]],
                 longest_wait: float) -> None:
        """shots: all there are. judge: takes the contacts of picked ones and gives those that count;
        called once a pass. longest_wait: seconds without news before the first pass."""
        self.judge, self.longest_wait, self.news = judge, longest_wait, threading.Condition()
        self.without_label: set[ShotNumber] = set(shots)
        self.picked: set[ShotNumber] = set()
        self.first: dict[ShotNumber, Contact] = {}
        self.taken: set[ShotNumber] = set()  # by a pass
        self.last_news_at = time.monotonic()
        self.outcome_by_shot: dict[ShotNumber, Future] = {shot: Future() for shot in self.without_label}
        threading.Thread(target=self._judge_in_passes, daemon=True).start()

    def note_pick(self, shot: ShotNumber, is_picked: bool) -> None:
        """The label of a shot is in."""
        with self.news:
            self.without_label.discard(shot)
            if is_picked:
                self.picked.add(shot)
            else:
                self.outcome_by_shot[shot].set_result(None)
            self._tell()

    def outcome_of(self, shot: ShotNumber, contact: Contact) -> Contact:
        """Waits. Returns the contact that counts: this one itself if nothing changed."""
        with self.news:
            self.first[shot] = contact
            self._tell()
        return self.outcome_by_shot[shot].result() or contact

    def _tell(self) -> None:
        """Only while holding `news`."""
        self.last_news_at = time.monotonic()
        self.news.notify_all()

    def _next_contacts(self) -> dict[ShotNumber, Contact]:
        """Waits for the contacts of the next pass. Empty once every shot was judged."""
        with self.news:
            while True:
                waiting = sorted((self.picked & set(self.first)) - self.taken)
                is_complete = not (self.without_label or self.picked - set(self.first))
                quiet_until = self.last_news_at + self.longest_wait
                found = [shot for shot in waiting if self.first[shot]["frame"] is not None]
                can_start = len(found) >= FEWEST_CONTACTS
                is_late = can_start and time.monotonic() >= quiet_until
                if is_complete or is_late or waiting and self.taken:
                    self.taken.update(waiting)
                    return {shot: self.first[shot] for shot in waiting}
                self.news.wait(max(quiet_until - time.monotonic(), 0) if can_start else None)

    def _judge_in_passes(self) -> None:
        """Judges, and lets the shots of each pass go on."""
        while contacts := self._next_contacts():
            try:
                judged = self.judge(contacts)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                judged = {}
            for shot, contact in contacts.items():
                self.outcome_by_shot[shot].set_result(judged.get(shot, contact))
