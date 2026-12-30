"""Plays a finished run of the chain again and stores what every Workflow was sent and answered.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/local_vs_hosted/record_inputs.py STORED_RUN VIDEO WORK_FOLDER

The order of steps is that of pipeline/workflows_run/run.py, imported and not changed. What Gemini said
(picks, rough contact, exact contact) is taken from the stored run and not asked again, so every
later step gets the inputs of that run. The other hosted definitions are asked at Roboflow once
more, about 30 calls, because the stored run did not keep their answers. kick3d-sheets runs here:
its answer is in the stored run as JPEG files.
WORK_FOLDER/calls gets one JSON file a call: {name, inputs, answers, seconds, ran}.
"""
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/workflows_run"))
import run as chain  # noqa: E402

GEMINI = ("kick3d-pick", "kick3d-contact", "kick3d-contact-exact")
MOST_HOSTED_CALLS = 45


class StoredAnswers:
    """What Gemini's three Workflows answered in the stored run."""

    def __init__(self, run_folder: Path) -> None:
        """run_folder: of the stored run."""
        events = [json.loads(line) for line in (run_folder / "events.jsonl").open()]
        self.shots = next(event["shots"] for event in events if event["step"] == "cuts")
        self.picks = [{key: event.get(key) for key in
                       ("shot", "picked", "why", "kind", "description")}
                      for event in events if event["step"] == "pick"]
        self.contacts = {event["shot"]: event for event in events if event["step"] == "contact"}
        self.box_by_shot = {int(file.stem.split("_")[1]): json.loads(file.read_text())["box"][0]
                            for file in run_folder.glob("trace_*.json")}

    def shot_with(self, frame: int) -> int:
        """The number of the shot this frame is in."""
        return next(number for number, (first, last, *_) in enumerate(self.shots)
                    if first <= frame <= last)

    def answer(self, name: str, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        """The rows the definition answered with."""
        if name == "kick3d-pick":
            return [{"picks": self.picks}]
        if name == "kick3d-contact":
            shot = self.shot_with(inputs["frames"][0][0])
            return [{"frame": self.contacts.get(shot, {}).get("coarse"), "confidence": None}]
        shot = self.shot_with(inputs["numbers"][0])
        contact = self.contacts[shot]
        return [{"frame": contact["frame"], "confidence": contact["confidence"],
                 "why": contact["why"], "kicker_box": self.box_by_shot.get(shot)}]


class RecordingWorkflows(chain.Workflows):
    """Calls as the chain does, except Gemini's Workflows, and stores every hosted definition's."""

    def __init__(self, out: Path, stored: StoredAnswers) -> None:
        """out: the work folder."""
        super().__init__(out)
        self.stored, self.folder = stored, out / "calls"
        self.folder.mkdir(exist_ok=True)
        for old in self.folder.glob("*.json"):
            old.unlink()
        self.count_lock, self.calls, self.hosted_calls = threading.Lock(), 0, 0

    def ask_rows(self, name: str, inputs: dict[str, Any],
                 asked_definitions: list[str]) -> list[dict[str, Any]]:
        """As in run.py."""
        if chain.STEPS[name][0] == chain.LOCAL:
            return super().ask_rows(name, inputs, asked_definitions)
        with self.count_lock:
            self.calls += 1
            number = self.calls
        sent = json.dumps(inputs)       # now: run.py changes a view while it is being used
        started = time.time()
        if name in GEMINI:
            answers, ran = self.stored.answer(name, inputs), "stored"
            asked_definitions.append(name)
        elif name == "kick3d-sheets":
            with self.laptop_slots:
                answers, ran = self._run_here(name, inputs), "local"
            asked_definitions.append(name)
        else:
            with self.count_lock:
                self.hosted_calls += 1
                if self.hosted_calls > MOST_HOSTED_CALLS:
                    raise RuntimeError("more hosted calls than planned")
            answers, ran = super().ask_rows(name, json.loads(sent), asked_definitions), "hosted"
        seconds = round(time.time() - started, 2)
        (self.folder / ("%03d_%s.json" % (number, name))).write_text(
            '{"name": %s, "ran": %s, "seconds": %s, "answers": %s, "inputs": %s}'
            % (json.dumps(name), json.dumps(ran), seconds, json.dumps(answers), sent))
        return answers


def main() -> None:
    """Plays the run."""
    stored_run, video, out = (Path(argument).resolve() for argument in sys.argv[1:4])
    chain.make_empty_folder(out)
    events, workflows = chain.Events(out), RecordingWorkflows(out, StoredAnswers(stored_run))
    kick_chain = chain.KickChain(video, out, "local", workflows, events)
    try:
        kick_chain.run()
        chain.write_end_of_run(kick_chain, 0, None)
    finally:
        print("hosted calls:", workflows.hosted_calls, flush=True)
        workflows.stop_workers()
        chain.os._exit(0)


if __name__ == "__main__":
    main()
