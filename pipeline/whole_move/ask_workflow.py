"""Asks a hosted Workflow definition through the key helper, and keeps every answer.

An answer that is kept is read again, so a second run costs nothing. FOLDER/paid.jsonl gets a line
for every paid request, with its seconds.
"""
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import clip

sys.path.append(str(clip.ROOT / "workflows_hosted"))
import hosted  # noqa: E402

ANSWERS = clip.FOLDER / "answers"
PAID = clip.FOLDER / "paid.jsonl"
MOST_PAID = 1200  # paid requests in one folder, all runs together
LOCK = threading.Lock()


def paid_so_far() -> int:
    """Paid requests written down for this folder."""
    return len(PAID.read_text().splitlines()) if PAID.exists() else 0


def ask(definition: str, inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """The outputs, one row a picture. definition: its path from the project folder, no .json.

    Raises RuntimeError at the limit of paid requests.
    """
    ANSWERS.mkdir(exist_ok=True)
    text = json.dumps([definition, inputs], sort_keys=True).encode()
    kept = ANSWERS / (Path(definition).name + "_" + hashlib.sha1(text).hexdigest()[:24] + ".json")
    if kept.exists():
        return json.loads(kept.read_text())
    if paid_so_far() >= MOST_PAID:
        raise RuntimeError("the limit of %d paid requests is reached" % MOST_PAID)
    started = time.time()
    rows, _ = hosted.run("../" + definition, inputs)
    with LOCK, open(PAID, "a") as file:
        file.write(json.dumps(dict(
            definition=Path(definition).name, seconds=round(time.time() - started, 2),
            sent_mb=round(len(text) / 1e6, 2), at=round(started, 1))) + "\n")
    kept.write_text(json.dumps(rows))
    return rows
