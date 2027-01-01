"""The reasons a run wrote, in words. In the events a failed check has its values as Python wrote them, such as
"{'as named': 24, 'legs swapped': 31}".

Every limit said here is read from the text that the run wrote beside the value.
"""
import ast
import re
import statistics
from collections.abc import Callable
from typing import Any

from clean_text import in_one_line

SIDES = ("left", "right")
FEW = 6  # a longer list of numbers is said as its smallest and largest


def as_reasons(why: Any) -> list[str]:
    """`why` of an event as texts: it is a list, one text, or nothing."""
    return [in_american(without_lists(in_one_line(str(reason)))) for reason in (why if isinstance(why, list) else [why]) if reason]


NUMBER = r"-?\d+(?:\.\d+)?"
STRETCH = r"\[%s, %s\]" % (NUMBER, NUMBER)  # of time: its start and end, in seconds


def without_lists(text: str) -> str:
    """Values that Python wrote into a reason, in words: "there: [[-0.2, 0.1]]" as "there: -0.2 to 0.1 s", a long
    row of numbers as its smallest and largest, and a failed check that is told within another reason."""
    for name in WORDS:
        text = re.sub(r"%s: (\{.*?\}) \(should be ((?:[^()]|\([^()]*\))*)\)" % name,
                      lambda found: say_check_within(name, found), text)
    text = re.sub(r"(there: |'(?:arms|legs)': )\[(%s(?:, %s)*)\]" % (STRETCH, STRETCH), lambda found: (
        found[1] + " and ".join("%s to %s s" % stretch for stretch in re.findall(
            r"\[(%s), (%s)\]" % (NUMBER, NUMBER), found[2]))), text)
    text = re.sub(r"\[(%s(?:, %s){%d,})\]" % (NUMBER, NUMBER, FEW),
                  lambda found: say_value(list(map(float, found[1].split(", ")))), text)
    return re.sub(r"\{('(?:arms|legs)': [^{}\[\]]+)\}",
                  lambda found: re.sub(r"'(arms|legs)':", r"\1", found[1]), text)


def say_check_within(name: str, found: "re.Match[str]") -> str:
    """A failed check that was found in a text, in words, or as it is there if its value is not Python's."""
    try:
        value = ast.literal_eval(found[1])
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return found[0]
    return say_check(name, {"value": value, "limit": found[2]})


def in_american(text: str) -> str:
    """The spelling of everything a reader sees here. The pipeline's own texts have the British one."""
    return re.sub(r"\b([Cc]enti|[Mm]illi|[Kk]ilo)?([Mm])etre", r"\1\2eter", text).replace("centre", "center")


def percents_in(limit: str) -> list[float]:
    """The percentages of a limit, in its order."""
    return [float(number) for number in re.findall(r"([\d.]+)%", limit)]


def say_limb_changes(value: Any, limit: str) -> str | None:
    """value: {limb: [left, right]}, each [its length in meters, how far off that it is at 8 in 10 instants,
    in cm], or None if not seen."""
    most_in_middle, most_in_worst = percents_in(limit)[:2]
    changes = {"%s %s" % (side, limb): change / length
               for limb, sides in value.items() if None not in sides
               for side, (length, change) in zip(SIDES, sides)}
    too_much = sorted((limb for limb in changes if changes[limb] > most_in_worst), key=lambda limb: -changes[limb])
    middle = statistics.median(changes.values())
    parts = []
    if too_much:
        parts.append("%s (at most %g%% for any limb)" % (
            ", ".join("%s by %.0f%%" % (limb, changes[limb]) for limb in too_much), most_in_worst))
    if middle > most_in_middle:
        parts.append("the middle one of all limbs by %.0f%% (at most %g%%)" % (middle, most_in_middle))
    return "limbs change their length during the motion: " + "; ".join(parts) if parts else None


def say_other_body(value: Any, limit: str) -> str | None:
    """value: {naming of left and right: how far the motion is from the body at contact, in cm}."""
    most = re.search(r"within ([\d.]+) cm", limit)
    nearest = min(value, key=value.get)
    says = "at contact the motion is %g cm from the 3D body of the contact step (at most %s cm)" % (
        value["as named"], most[1])
    if nearest == "as named":
        return says if value[nearest] > float(most[1]) else None  # rounded, or another naming is as near
    return says + ", and nearer with %s (%g cm)" % (nearest, value[nearest])


def say_uneven_limbs(value: Any, limit: str) -> str | None:
    """value: {limb: [left, right]}, lengths in meters."""
    most = percents_in(limit)[0]
    uneven = ["%s %.0f cm left, %.0f cm right" % (limb, 100 * left, 100 * right)
              for limb, (left, right) in value.items()
              if left and right and 100 * abs(left - right) > most * max(left, right)]
    return "left and right limbs differ in length: %s (at most %g%%)" % ("; ".join(uneven), most) if uneven else None


WORDS: dict[str, Callable[[Any, str], str | None]] = {  # the check's name: what says it
    "limbs keep their length": say_limb_changes,
    "same body as at contact": say_other_body,
    "left and right limbs alike": say_uneven_limbs,
}


def say_value(value: Any) -> str:
    """Any value of a check without the signs of a programming language."""
    if isinstance(value, dict):
        return ", ".join("%s %s" % (name, say_value(part)) for name, part in value.items()) or "none"
    if isinstance(value, list):
        numbers = all(isinstance(part, (int, float)) for part in value)
        if numbers and len(value) > FEW:
            return "%g to %g" % (min(value), max(value)) if min(value) != max(value) else "%g each" % value[0]
        return ", ".join(map(say_value, value)) or "none"
    return "not known" if value is None else str(value).replace("_", " ")


def say_check(name: str, check: dict[str, Any]) -> str:
    """Why a check failed."""
    value, limit = check.get("value"), str(check.get("limit"))
    says = None
    if name in WORDS and isinstance(value, dict):
        try:
            says = WORDS[name](value, limit)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, ZeroDivisionError, statistics.StatisticsError):
            pass  # an older run wrote it in another form: then as any other
    return in_american(says or "%s: %s (should be %s)" % (name, say_value(value), limit))


def say_reasons(event: dict[str, Any]) -> list[str]:
    """`why` of an event, each failed check in words and the rest as it is."""
    failed = {name: check for name, check in (event.get("checks") or {}).items() if check.get("ok") is False}
    why, said = event.get("why") or [], []
    for reason in why if isinstance(why, list) else [why]:
        name = next((name for name in failed if str(reason).startswith(name + ": ")), None)
        said += [say_check(name, failed[name])] if name else as_reasons(reason)
    return said
