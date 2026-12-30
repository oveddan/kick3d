"""Records every fixture of the golden tests from the original code.

    pipeline/workflow/.venv/bin/python -B tests/golden/record.py --source CHECKOUT [--data REPOSITORY]

--source: a checkout of the code to record from, git `d28-all`. Never give it a working tree in
          which the code is being changed.
--data:   where the stored runs lie that are not in git; by default the repository of this file.
Nothing is asked of a network. The stored runs are only read."""
import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# In this order: other scenarios read the recorded answers of the motion block.
SCENARIO_MODULES = ("motion_block_scenarios", "laptop_block_scenarios", "sequence_scenarios",
                    "body_scenarios", "ball_scenarios", "chain_scenarios", "passer_scenarios",
                    "contact_scenarios", "refusal_scenarios", "missing_number_scenarios")


def _record_inputs(data_root: Path) -> None:
    """What is fed in: numbers of stored runs."""
    import chain_stories
    import codec
    import contact_inputs
    import fixture_files
    import kicks
    import passer_inputs
    stored = {name: kicks.stored_kick(data_root, name) for name in kicks.KICKS}
    for name, kick in stored.items():
        fixture_files.write("inputs", "kick_" + name, codec.encode(kick, brief=True))
    for name in chain_stories.STORED_RUNS:
        fixture_files.write("inputs", "chain_" + name, chain_stories.story(data_root, name))
    cut_out = {**passer_inputs.everything(data_root), **contact_inputs.everything(data_root)}
    for name, content in cut_out.items():
        fixture_files.write("inputs", name, content)
    space = kicks.block_namespace()
    for name in kicks.TRACKED_KICKS:
        fixture_files.write("inputs", "tracks_" + name, kicks.tracks_of(space, stored[name]))
    for name, calls in kicks.recorded_calls(space, stored).items():
        fixture_files.write("calls", name, calls)


def _record_answers() -> None:
    """What the original code answers in every scenario."""
    import codec
    import fixture_files
    import scenarios
    for module in SCENARIO_MODULES:
        importlib.import_module(module)
    for name, run in scenarios.SCENARIOS.items():
        fixture_files.write("answers", name, codec.encode(run(), brief=True))
        print("recorded", name, flush=True)


def _arguments() -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=HERE.parents[1])
    return parser.parse_args()


def main() -> None:
    """Replaces the whole fixtures folder."""
    options = _arguments()
    if not (options.source / "pipeline/live/sequence.py").is_file():
        sys.exit("no checkout at %s; make one with: git worktree add FOLDER d28-all"
                 % options.source)
    # Read by names.py when it is imported, which therefore happens only after this.
    os.environ["KICK3D_GOLDEN_SOURCE"] = str(options.source.resolve())
    os.environ.pop("KICK3D_KEYHELPER", None)
    sys.path.insert(0, str(HERE))
    import closed_network
    import fixture_files
    closed_network.close()
    shutil.rmtree(fixture_files.FIXTURES, ignore_errors=True)
    _record_inputs(options.data.resolve())
    _record_answers()


if __name__ == "__main__":
    main()
