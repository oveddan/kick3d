"""Finds the toes of an offline scene's players and puts them into its file.

    pipeline/workflow/.venv/bin/python -B app/scene_format/add_toes.py k3d-seriea-pass-all

The scene needs a row in sources.py that says where its toes go (`toes`). To be run again whenever
the scene was built again. The local pose service must be running (pipeline/live/vitpose_server.py).
"""
import json
import sys

from convert import convert, write_scene
from offline_scene import ask_passer
from sources import chosen_sources


def main() -> None:
    """Toes, file and check sheets, one scene after the other."""
    for source in chosen_sources(sys.argv[1:]):
        if not source.toes:
            raise SystemExit(f"{source.name}: its row in sources.py has no `toes`")
        print_players(ask_passer(source, "toes.py"))
        write_scene(source.file, convert(source))
        print("written", source.file.name)
        print_views(ask_passer(source, "toes_check.py", source.name))


def print_players(players: dict[str, dict]) -> None:
    """What toes.py says of each player, one line each."""
    for role, numbers in players.items():
        print(role, json.dumps(numbers))


def print_views(views: dict[str, dict]) -> None:
    """How far the file's toes are from the pictures, one line a view."""
    for shot, numbers in views.items():
        print("shot", shot, json.dumps(numbers))


if __name__ == "__main__":
    main()
