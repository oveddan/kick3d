"""A run without the switches of the contact step tells the page what it told before they were there:
the same events, with the same fields in the same order. Every answer is made up; nobody is asked.

default_events.json was written by this file with the code of 4f6f3b9, before the switches:

    python3 -B -m tests.test_default_events

Shots are worked on side by side, so the order is compared for each shot, and for the events about the
whole run.
"""
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
import tests.test_workflow_order as order
from tests.test_workflow_order import our_own_model_draws  # noqa: F401  (a fixture)
from tests.workflow_engine import runner

STORED = Path(__file__).with_name("default_events.json")
CHAINS = [runner.KickChain, runner.EarlyKickChain, runner.PerShotKickChain]
# Each pair is told by two threads, in whichever order they get there.
SIDE_BY_SIDE = {"camera": "view", "joints": "view", "body3d": "body", "body3d_seq_started": "body"}


def stream_of(run: Any) -> dict[str, list[list[str]]]:
    """{shot, or "run", or "pick of" a shot: [[step, field, field, ...] of each event]}.

    The label of a shot comes whenever it does, so it is a list of its own. Left out is what depends
    on which thread is first: what a shot tells before its label drops it, events made of the views
    so far, and the mark of a shot without a label. Neighbors SIDE_BY_SIDE are sorted by name.
    """
    stream: dict[str, list[list[str]]] = {}
    for event in run.events():
        step, shot = event["step"], event.get("shot", "run")
        if "from_shots" in event or (shot not in ("run", *order.PICKED_SHOTS)
                                     and step not in ("sheet", "pick")):
            continue
        told = stream.setdefault("pick of %s" % shot if step == "pick" else str(shot), [])
        told.append([step, *(name for name in event if name not in ("step", "provisional"))])
        if (len(told) > 1 and told[-2][0] > step
                and SIDE_BY_SIDE.get(step, 0) == SIDE_BY_SIDE.get(told[-2][0], 1)):
            told[-2:] = told[:-3:-1]
    return stream


def run_by_default(folder: Path, chain_class: type) -> Any:
    """A whole run with nothing switched on."""
    run = order.RunInBackground(folder, chain_class, [])
    run.job.result(order.LONGEST_WAIT)
    return run


@pytest.mark.parametrize("vitpose", [False, True])
@pytest.mark.parametrize("chain_class", CHAINS)
def test_a_default_run_tells_what_it_always_told(tmp_path: Path, chain_class: type, vitpose: bool,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """Event by event and field by field."""
    monkeypatch.setattr(runner, "VITPOSE_DRAWS", vitpose)
    stored = json.loads(STORED.read_text())
    told = stream_of(run_by_default(tmp_path / "run", chain_class))
    assert told == stored["%s, %s" % (chain_class.__name__, "vitpose" if vitpose else "our model")]


def write_stored() -> None:
    """What the code of today tells. Only to be run when a default run is meant to change."""
    stored = {}
    for vitpose in (False, True):
        runner.VITPOSE_DRAWS = vitpose
        for chain_class in CHAINS:
            with tempfile.TemporaryDirectory() as folder:
                stored["%s, %s" % (chain_class.__name__, "vitpose" if vitpose else "our model")] = (
                    stream_of(run_by_default(Path(folder) / "run", chain_class)))
    # a line for the events of each shot
    runs = ["%s: {\n%s\n}" % (json.dumps(name), ",\n".join(
        " %s: %s" % (json.dumps(about), json.dumps(told)) for about, told in sorted(stream.items())))
            for name, stream in sorted(stored.items())]
    STORED.write_text("{\n%s\n}\n" % ",\n".join(runs))


if __name__ == "__main__":
    write_stored()
