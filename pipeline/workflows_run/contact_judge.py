"""The judge of the contact step: what it is shown, how its answer is read, and what follows from it.

Nothing here asks anybody or reads a picture: run.py makes the requests (`KickChain.judge_contacts`)
and blocks_local.py draws the sheet. Only with KICK3D_CONTACT_JUDGE=1.

Words used here:
  contact   kick3d-contact-exact's answer about one shot: {frame, confidence, kicker_box, why, ...}
  verdict   the judge's answer about one contact: {event, timing, number_at_contact, player, feedback}
  row       one contact on the judge's sheet: its frame in the middle, a few either side
"""
import threading
import traceback
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from typing import Any

ShotNumber = int
Contact = dict[str, Any]
Verdict = dict[str, Any]
Row = dict[str, Any]
Correction = dict[str, Any]

# ---- the sheet
PICTURES_EACH_SIDE = 3  # of the chosen frame
SECONDS_BETWEEN_PICTURES = 0.2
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

FEWEST_VIEWS = 2  # the judge alone never leaves fewer
# How near a verdict is to being right, to choose which dropped views come back.
RANK_BY_EVENT = {SCORING_CONTACT: 3, CANNOT_TELL: 2, "assist": 1, "other_touch": 1, NO_CONTACT: 0}


def plan_row(contact: Contact, shot_range: list[Any], pictures_per_second: float) -> Row:
    """What one row of the sheet shows.

    frames: the frame numbers from left to right, None where the shot has no such frame; the middle
    one is the contact. window: [left, top, width, height] of what is shown, and box: the kicker's,
    [left, top, right, bottom]; both as parts of the frame, 0 to 1.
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
    return dict(frames=frames, window=[*corner, part, part], box=[left, top, right, bottom])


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


def is_wrong(verdict: Verdict) -> bool:
    """Whether the contact is asked for again: the chosen frame is of another event.

    One the judge cannot tell about stays. Nor does its word on the timing move a frame: it sees a
    picture every SECONDS_BETWEEN_PICTURES. That is only written down.
    """
    return verdict["event"] not in (SCORING_CONTACT, CANNOT_TELL)


def feedback_sentence(verdict: Verdict) -> str:
    """What is put behind a prompt when the contact is asked for again."""
    return "A first answer was judged wrong: %s" % (verdict["feedback"] or IN_WORDS[verdict["event"]])


def decide(first: dict[ShotNumber, Contact], first_verdicts: dict[ShotNumber, Verdict],
           second: dict[ShotNumber, Contact], second_verdicts: dict[ShotNumber, Verdict]
           ) -> tuple[dict[ShotNumber, Contact], list[Correction]]:
    """The contact of each judged shot, and what happened to it.

    first: contacts with a frame, all judged. second: the new answers for the wrong ones, those with
    a frame judged too. A wrong one is replaced if its new answer is now the scoring contact, else
    dropped: its contact then has no frame and says why. If fewer than FEWEST_VIEWS are left, the
    best of the dropped come back.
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
            continue
        if new_verdict and new_verdict["event"] == SCORING_CONTACT:
            contacts[shot] = redone
            row.update(outcome="fixed", kept_frame=redone["frame"])
            continue
        row.update(outcome="dropped", kept_frame=None,
                   reason=why_dropped(verdict, redone, new_verdict))
        contacts[shot] = no_contact(row["reason"])
    bring_back_the_best(contacts, corrections, first, second)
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


def best_answer(row: Correction, first: dict[ShotNumber, Contact], second: dict[ShotNumber, Contact]
                ) -> tuple[tuple[int, float], ShotNumber, Contact]:
    """Of the two answers about a dropped shot the better one: (how good it is, shot, contact)."""
    shot = row["shot"]
    judged = [(row["first_verdict"], first[shot])]
    if row["second_verdict"]:
        judged.append((row["second_verdict"], second[shot]))
    ranked = [((RANK_BY_EVENT[verdict["event"]], contact.get("confidence") or 0), shot, contact)
              for verdict, contact in judged]
    return max(ranked, key=lambda answer: answer[0])


def bring_back_the_best(contacts: dict[ShotNumber, Contact], corrections: dict[ShotNumber, Correction],
                        first: dict[ShotNumber, Contact], second: dict[ShotNumber, Contact]) -> None:
    """Undoes drops until FEWEST_VIEWS are left, the verdict nearest to right first."""
    dropped = [best_answer(row, first, second)
               for row in corrections.values() if row["outcome"] == "dropped"]
    missing = max(FEWEST_VIEWS - (len(corrections) - len(dropped)), 0)
    for _, shot, contact in sorted(dropped, key=lambda answer: answer[0], reverse=True)[:missing]:
        contacts[shot] = contact
        corrections[shot].update(
            outcome="kept_for_want_of_views", kept_frame=contact["frame"],
            reason="kept though judged wrong: fewer than %d views would be left" % FEWEST_VIEWS)


class WaitingForJudge:
    """Holds every picked shot after its contact until all of them have one and were judged.

    The judge compares the shots, so it cannot start before. A shot that is not picked is let go at
    once. If judging fails, the contacts stay as they were.
    """

    def __init__(self, shots: Iterable[ShotNumber],
                 judge: Callable[[dict[ShotNumber, Contact]], dict[ShotNumber, Contact]]) -> None:
        """shots: all there are. judge: takes the contacts of the picked ones and gives those that
        count."""
        self.judge, self.lock, self.has_started = judge, threading.Lock(), False
        self.without_label: set[ShotNumber] = set(shots)
        self.picked: set[ShotNumber] = set()
        self.first: dict[ShotNumber, Contact] = {}
        self.outcome_by_shot: dict[ShotNumber, Future] = {shot: Future() for shot in self.without_label}

    def note_pick(self, shot: ShotNumber, is_picked: bool) -> None:
        """The label of a shot is in."""
        with self.lock:
            self.without_label.discard(shot)
            if is_picked:
                self.picked.add(shot)
            else:
                self.outcome_by_shot[shot].set_result(None)
            self._start_when_complete()

    def outcome_of(self, shot: ShotNumber, contact: Contact) -> Contact:
        """Waits. Returns the contact that counts: this one itself if nothing changed."""
        with self.lock:
            self.first[shot] = contact
            self._start_when_complete()
        return self.outcome_by_shot[shot].result() or contact

    def _start_when_complete(self) -> None:
        """Only while holding `lock`."""
        if not (self.has_started or self.without_label or self.picked - set(self.first)):
            self.has_started = True
            threading.Thread(target=self._judge_all, daemon=True).start()

    def _judge_all(self) -> None:
        """Judges, and lets every picked shot go on."""
        contacts = {shot: self.first[shot] for shot in sorted(self.picked)}
        try:
            judged = self.judge(contacts)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            judged = {}
        for shot, contact in contacts.items():
            self.outcome_by_shot[shot].set_result(judged.get(shot, contact))
