"""Every call this round makes to Roboflow is counted here, over all scripts, and stops at MOST."""
import json
import sys
import threading
import time

from places import CODE, WORK

sys.path.insert(0, str(CODE / "tools/keyhelper"))
import client  # noqa: E402

MOST = 2500
LOG = WORK / "calls.jsonl"
LOCK = threading.Lock()
MOST_MATCH = 1200  # the training without spare balls: about 500 to score it, the rest for upload and watching


def count_for_match() -> None:
    """From here on the calls belong to the training without spare balls, which has a log and a limit of its own."""
    global LOG, MOST
    LOG, MOST = WORK / "calls_match.jsonl", MOST_MATCH


def count(what: str) -> None:
    """Notes one call before it is made. Stops the script when the round has used its share."""
    with LOCK:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        used = len(LOG.read_text().splitlines()) if LOG.exists() else 0
        if used >= MOST:
            raise SystemExit("STOP: %d calls were allowed for this round" % MOST)
        with LOG.open("a") as log:
            log.write(json.dumps(dict(at=round(time.time()), what=what)) + "\n")


def post(what: str, url: str, headers: dict[str, str], body: bytes) -> bytes:
    """One POST through the key helper, tried twice more if the service fails. A refusal is never tried again."""
    for attempt in range(3):
        count(what)
        try:
            status, _, answer = client.request("POST", url, headers, body, 120)
        except client.KeyHelperError as error:
            if error.refused:
                raise SystemExit("STOP: refused: %s" % error) from error
            status, answer = 0, str(error).encode()
        if status == 200:
            return answer
        if 400 <= status < 500:
            raise SystemExit("STOP: HTTP %d for %s: %r" % (status, what, answer[:300]))
        time.sleep(4 * (attempt + 1))
    raise SystemExit("STOP: no answer for " + what)
