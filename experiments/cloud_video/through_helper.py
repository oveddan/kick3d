"""Calls to api.roboflow.com through the key helper, for the two timing tests in this folder.

No key is seen or sent from here: the helper adds it, and lets through only the calls listed in
check_cloud_job_call (tools/keyhelper/keyhelper.py).
"""
import json
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, NamedTuple

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# the client of the key helper
sys.path.insert(0, str(ROOT / "tools/keyhelper"))
import client  # noqa: E402

API_HOST = "api.roboflow.com"
WORKSPACE = "3d-sports"
WORKFLOW = "kick3d-stream-timing"
OUTPUT = "seen"                 # the output of that Workflow: what its Python block returned

CALL_TIMEOUT = 60               # seconds, as Roboflow's own client waits
PAUSE_BEFORE_RETRY = 2          # seconds
READ_ATTEMPTS = 3               # for calls that change nothing
LONGEST_ERROR = 600             # characters of an answer that are shown
FIRST_ERROR_STATUS = 300        # redirects are not followed, so they count as errors too
# The service may have done what was asked, although no good answer came
UNCLEAR_STATUSES = (408, 429, 500, 502, 503, 504)

Json = dict[str, Any]


class Call(NamedTuple):
    """One request to api.roboflow.com."""
    method: str
    path: str
    query: dict[str, str] = {}
    body: Json | None = None
    headers: dict[str, str] = {}

    def target(self) -> str:
        """The path with its query."""
        return self.path + ("?" + urllib.parse.urlencode(self.query) if self.query else "")


class CallFailed(Exception):
    """A call without a good answer. is_unclear: it may still have been carried out."""

    def __init__(self, message: str, is_unclear: bool) -> None:
        super().__init__(message)
        self.is_unclear = is_unclear


def require_helper() -> None:
    """Stop unless a key helper with the Roboflow key answers."""
    if not client.available("roboflow"):
        raise SystemExit("STOP: no key helper with the Roboflow key answers at $%s." % client.ENV)


def send(call: Call) -> Json:
    """Make one call through the helper and return its JSON answer. Raises CallFailed."""
    headers = {**call.headers, "X-Keyhelper": "1"}
    address = "%s/sdk/%s%s" % (client._base(), API_HOST, call.target())
    try:
        with requests.Session() as session:
            session.trust_env = False       # no proxy: the call must stay on this machine
            answer = session.request(call.method, address, headers=headers, json=call.body,
                                     timeout=CALL_TIMEOUT, allow_redirects=False)
    except requests.RequestException as error:
        raise CallFailed("%s %s: %s" % (call.method, call.path, type(error).__name__),
                         is_unclear=True) from error
    if answer.status_code >= FIRST_ERROR_STATUS:
        raise CallFailed("%s %s: HTTP %d %s" % (call.method, call.path, answer.status_code,
                                                answer.text[:LONGEST_ERROR]),
                         is_unclear=answer.status_code in UNCLEAR_STATUSES)
    return parse_answer(call, answer)


def parse_answer(call: Call, answer: requests.Response) -> Json:
    """The JSON of a good answer; {} if it is empty."""
    if not answer.content.strip():
        return {}
    try:
        return answer.json()
    except ValueError as error:
        raise CallFailed("%s %s: the answer is not JSON" % (call.method, call.path),
                         is_unclear=True) from error


def send_patiently(call: Call, attempts: int = READ_ATTEMPTS) -> Json:
    """The same, tried again after an unclear failure. Only for calls that are safe to repeat."""
    for _ in range(attempts - 1):
        try:
            return send(call)
        except CallFailed as error:
            if not error.is_unclear:
                raise
            print("trying again: %s" % error, flush=True)
            time.sleep(PAUSE_BEFORE_RETRY)
    return send(call)


def show(call: Call, note: str) -> None:
    """Print a call without making it. note: how often, or why."""
    print("\n%s https://%s%s   [%s]" % (call.method, API_HOST, call.target(), note))
    for name, value in call.headers.items():
        print("  %s: %s" % (name, value))
    if call.body is not None:
        print("  " + json.dumps(call.body, indent=1).replace("\n", "\n  "))


def find_block_answer(outputs: Any) -> Json | None:
    """What the Python block returned, from the outputs of one frame. None if it is not there."""
    value = outputs.get(OUTPUT) if isinstance(outputs, dict) else None
    if isinstance(value, str):              # a table of results may hold it as JSON text
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) and "ms" in value else None


def save(folder: Path, name: str, content: Any) -> None:
    """Write something as JSON into the folder of this run."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(content, indent=1) + "\n")


def print_table(result: Json) -> None:
    """Print a result, one line for each entry."""
    for name, value in result.items():
        print("%-36s %s" % (name, value))
