"""The contact sheets of kick3d-contact-exact, read by the decision block with a choice question.

README.md holds what was fixed before scoring.

    sheet.py build            # writes the definitions
    sheet.py offsets          # which frames the stored last sheets show (asks nobody)
    sheet.py table            # scores the stored answers, writes results.json (asks nobody)
    sheet.py ask whole|same MODEL [clip:n ...]
                              # hosted requests: needs KICK3D_KEYHELPER=http://127.0.0.1:8796

Run it as pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/contact_decision_sheet/sheet.py.

A contact sheet is one picture with 24 numbered tiles, each tile one video frame cropped round the
kicker. The first ("search") sheet shows 24 frames spread over the whole stretch that is searched,
the second ("last") sheet shows 24 consecutive frames round the tile named on the first.

"whole" runs the full chain with the decision block in it. "same" gives the decision block the two
sheets that were stored when the Gemini block was asked, so that only the block differs.

Each command has its own file, sheet_<command>.py. The shots are in sheet_shots.py, the layout of a
sheet is in sheet_layout.py.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from sheet_ask import ask_all  # noqa: E402
from sheet_build import build  # noqa: E402
from sheet_offsets import offsets  # noqa: E402
# Not all are used here: experiments/contact/contact_frame/decision_series/crops.py and the tests take them from this file.
from sheet_shots import (  # noqa: E402, F401
    KEEP, first_sheet_places, key, last_sheet_places, stretch, todo)
from sheet_table import table  # noqa: E402

OFFLINE_COMMANDS = {"build": build, "offsets": offsets, "table": table}


def main() -> None:
    """Run the command named on the command line."""
    command, *arguments = sys.argv[1:]
    if command == "ask":
        way, model, *only = arguments
        ask_all(way, model, only)
    else:
        OFFLINE_COMMANDS[command]()


if __name__ == "__main__":
    main()
