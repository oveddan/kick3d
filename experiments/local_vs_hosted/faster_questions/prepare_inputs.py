"""Rebuilds what the three Gemini Workflows were sent in one finished run of each clip. Asks nobody.

    pipeline/workflow/.venv/bin/python -B experiments/local_vs_hosted/faster_questions/prepare_inputs.py SCRATCHPAD WORK

The pictures come from the video through the chain's own local Workflows, unchanged; the shots, the
rough contact frames and the words about each shot come from the run's events.
WORK/inputs/CLIP/ gets pick.json, rough_N.json and exact_N.json: {inputs, stored}.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "pipeline/workflows_local"), str(ROOT / "pipeline/workflows_run")]
import engine  # noqa: E402
import kit  # noqa: E402
import run as chain  # noqa: E402

VIDEOS = {"yamal": "7fq5-PfVlCg/source.f299.mp4", "pulisic": "pulisic-bicycle-kick.mp4",
          "ronaldo": "Nt8198a0acA/source.f616.mp4", "seriea": "4ow3pfN9g88/source.mp4",
          "bellingham": "yfbTTmvIGG0/source.mp4", "debruyne": "RNVDMLhgVbk/source.f137.mp4",
          "vinicius": "PfofPAS4M2I/source.mp4", "nq": "nQh0yHggxbQ"}
DEFINITIONS = {name: json.loads((ROOT / "pipeline" / chain.STEPS[name][1]).read_text())
               for name in ("sheet-frames", "kick3d-sheets", "contact-frames")}


def ask(name: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """The answer of a definition, from the engine here."""
    return engine.plain(engine.run(DEFINITIONS[name], inputs)[0])[0]


def prepare(clip: str, run_folder: Path, out: Path) -> None:
    """The inputs of one clip."""
    out.mkdir(parents=True, exist_ok=True)
    video = ROOT / "video" / VIDEOS[clip]
    if video.is_dir():
        [video] = [file for file in video.glob("source*.mp4")][:1]
    events = [json.loads(line) for line in (run_folder / "events.jsonl").open()]
    cuts = next(event for event in events if event["step"] == "cuts")
    contacts = {event["shot"]: event for event in events if event["step"] == "contact"}
    picks = {event["shot"]: event for event in events if event["step"] == "pick"}

    def one_shot(number: int) -> dict[str, Any]:
        """The sheets of a shot, and the pictures round its rough contact."""
        shot = cuts["shots"][number]
        taken = ask("sheet-frames", dict(path=str(video), n=number, shot=shot))
        sheets = ask("kick3d-sheets", dict(pictures=taken["pictures"], row=taken["row"]))
        rough = dict(sheet=[dict(type="base64", value=sheets["coarse"])],
                     frames=[taken["row"]["frames"]])
        contact = contacts.get(number)
        (out / ("rough_%d.json" % number)).write_text(json.dumps(
            dict(inputs=rough, picked=picks[number]["picked"],
                 stored=contact and contact["coarse"])))
        if contact and contact["coarse"] is not None:
            around = ask("contact-frames",
                         dict(path=str(video), shot=shot, coarse=contact["coarse"]))
            exact = dict(frames=around["pictures"], numbers=around["numbers"],
                         words=picks[number]["description"] or "")
            (out / ("exact_%d.json" % number)).write_text(json.dumps(
                dict(inputs=exact, stored=contact["frame"], coarse=contact["coarse"])))
        return sheets

    with ThreadPoolExecutor(3) as threads:
        sheets = list(threads.map(one_shot, range(len(cuts["shots"]))))
    pick = dict(sheets=[dict(type="base64", value=each["sheet"]) for each in sheets],
                shots=[each["shot"] for each in sheets], fps=cuts["fps"])
    for number, sheet in enumerate(pick["sheets"]):
        (out / ("label_%d.json" % number)).write_text(json.dumps(dict(inputs=dict(sheets=[sheet]))))
    (out / "pick.json").write_text(json.dumps(
        dict(inputs=pick, stored=[number for number, row in sorted(picks.items()) if row["picked"]])))
    print(clip, video.name, "shots", len(sheets), "exact", len(list(out.glob("exact_*"))),
          "same sheets", all((run_folder / "sheets" / ("coarse_%d.jpg" % number)).read_bytes()
                             == __import__("base64").b64decode(each["coarse"])
                             for number, each in enumerate(sheets)), flush=True)


def main() -> None:
    """All eight clips."""
    scratchpad, work = Path(sys.argv[1]), Path(sys.argv[2])
    kit.paths()
    for clip in VIDEOS:
        prepare(clip, scratchpad / "early" / clip / "normal-1", work / "inputs" / clip)


if __name__ == "__main__":
    main()
