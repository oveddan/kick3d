"""Roboflow's eval service, reached through the key helper: requests, new tries, reading answers."""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from email.message import Message
from pathlib import Path
from typing import Any, Never

from contact_report import Seconds

# Roboflow's addresses. The key helper takes them after "/sdk/", without "https://".
WORKSPACE = "3d-sports"
API_WITHOUT_SCHEME = "api.roboflow.com/workspaces/%s/workflow-evals" % WORKSPACE
API = "https://" + API_WITHOUT_SCHEME

RETRY_PAUSES = (3, 10, 30, None)         # seconds before each new try; None: no more tries
LONGEST_PAUSE = 600              # seconds; if the service asks for more, the program stops
EXTRA_PAUSE = 2                  # seconds added to the pause the service asks for
# Seconds between the starts of two requests: at most 38 in 5 minutes; Roboflow allows about 50.
SECONDS_BETWEEN_CALLS = 8
CALL_TIMEOUT = 330               # seconds to wait for one answer
ROWS_PER_PAGE = 50               # rows asked for at once when a list is read
LONG_ERROR, SHORT_ERROR = 1500, 600      # characters of an answer shown in an error message
MILLISECONDS_IN_SECOND = 1000

# HTTP statuses that decide whether a request is sent again
PAYMENT_NEEDED = 402
TOO_MANY_REQUESTS = 429
SERVER_ERRORS = 500              # this and above: the fault is the service's
HELPER_GOT_NO_ANSWER = (502, 504)        # from the key helper: the service did not answer it
NO_ANSWER = 599                  # our own number for an answer that never came or was not JSON

JsonObject = dict[str, Any]      # decoded JSON whose shape the service decides


def stop(text: str) -> Never:
    """End the program with an error message."""
    sys.exit("run_eval.py: " + text)


def shorten(answer: Any, length: int) -> str:
    """The start of an answer as text, for an error message."""
    return json.dumps(answer)[:length]


def open_through_helper(request: urllib.request.Request, timeout: Seconds) -> Any:
    """Send a request to the key helper, past any proxy, and return its answer read as JSON."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read() or b"null")


def pause_before_retry(status: int, headers: Message, planned_pause: int | None) -> int | None:
    """Seconds to wait before the next try: what the service asks for, or else what was planned.

    Returns None if there is no next try. Stops the program if the service asks for more than ten
    minutes.
    """
    asked = headers.get("Retry-After") or ""
    # KNOWN ISSUE (2026-12-28): after the last try (planned_pause None) a long limit is reported as
    # a plain HTTP 429, without the time at which it opens again.
    if status != TOO_MANY_REQUESTS or planned_pause is None or not asked.isdigit():
        return planned_pause
    pause = int(asked) + EXTRA_PAUSE
    if pause > LONGEST_PAUSE:
        opens_again = time.strftime("%a %H:%M", time.localtime(time.time() + pause))
        stop("Roboflow's long limit on eval calls is reached; it opens again at %s. Run the same "
             "command then: what is there is used again" % opens_again)
    print(time.strftime("%H:%M:%S"), "too many requests: waiting", pause, "s", flush=True)
    return pause


def may_try_again(status: int, text: str) -> bool:
    """Whether a failed request may be sent again. text: the answer that came with the status."""
    refused_by_helper = '"keyhelper": true' in text and status not in HELPER_GOT_NO_ANSWER
    if refused_by_helper or status == PAYMENT_NEEDED:
        return False
    return status == TOO_MANY_REQUESTS or status >= SERVER_ERRORS


def request_headers(method: str) -> dict[str, str]:
    """The headers of a request. The key lets the service see that a repeated POST is the same."""
    headers = {"X-Keyhelper": "1", "Accept": "application/json",
               "Content-Type": "application/json"}
    if method == "POST":
        headers["Idempotency-Key"] = str(uuid.uuid4())
    return headers


class Service:
    """Roboflow's eval service, reached through the key helper, or only pretended in a dry run."""

    def __init__(self, helper: str, dry_run: bool, out: Path) -> None:
        """helper: the key helper's address. dry_run: send nothing. out: folder for the answers."""
        self.helper = helper
        self.dry_run = dry_run
        self.out = out
        self.sent = 0              # requests so far, printed at the end of a dry run
        self.pretended = 0         # answers made up so far, so that each gets its own id
        self.next_call_at = 0.0    # clock time before which no request may start

    def call(
        self,
        method: str,
        path: str,
        body: JsonObject | None = None,
        save_as: str | None = None,
        **query: str | int,
    ) -> Any:
        """One request; returns the answer.

        path: what follows the address of the eval service. body: sent as JSON. save_as: the file
        in the run's folder that keeps the answer. query: what follows the "?".
        """
        if query:
            path += "?" + urllib.parse.urlencode(query)
        data = None if body is None else json.dumps(body).encode()
        self.sent += 1
        if self.dry_run:
            print("%-4s %s%s  %d bytes" % (method, API, path, len(data or b"")))
            return self.pretend()
        answer = self.send(method, path, data)
        if save_as:
            (self.out / save_as).write_text(json.dumps(answer, indent=1))
        return answer

    def wait_for_turn(self) -> None:
        """Wait until the next request may start, so that Roboflow's short limit is not hit."""
        time.sleep(max(0.0, self.next_call_at - time.time()))
        self.next_call_at = time.time() + SECONDS_BETWEEN_CALLS

    def send(self, method: str, path: str, data: bytes | None) -> Any:
        """Send a request, up to four times, and return the answer.

        A 429, a 5xx or a lost answer is tried again with the same Idempotency-Key, so nothing is
        made twice. Everything else ends the program.
        """
        headers = request_headers(method)
        address = self.helper + "/sdk/" + API_WITHOUT_SCHEME + path
        for pause in RETRY_PAUSES:
            self.wait_for_turn()
            request = urllib.request.Request(address, data, headers, method=method)
            try:
                return open_through_helper(request, CALL_TIMEOUT)
            except urllib.error.HTTPError as error:
                status, text = error.code, error.read().decode("utf8", "replace")
                pause = pause_before_retry(status, error.headers, pause)
            except (OSError, ValueError) as error:
                status, text = NO_ANSWER, "%s: %s" % (type(error).__name__, error)
            if pause is None or not may_try_again(status, text):
                stop("%s %s: HTTP %d %s" % (method, path, status, text[:LONG_ERROR]))
            time.sleep(pause)

    def pretend(self) -> JsonObject:
        """An answer for a dry run that has everything any of the callers reads."""
        self.pretended += 1
        number = self.pretended
        return {"id": "ID%d" % number, "uploadId": "UPLOAD%d" % number,
                "artifactId": "PICTURE%d" % number, "uploadUrl": None, "state": "completed",
                "items": [], "valid": True}

    def all_rows(self, path: str, save_as: str | None = None) -> list[JsonObject]:
        """All rows of a list, which the service gives a page at a time.

        save_as: start of the file names under which the pages are stored.
        """
        rows, page_number, cursor = [], 0, None
        while True:
            # The cursor of one answer asks for the page after it.
            next_page = {"cursor": cursor} if cursor else {}
            file_name = "%s_%d.json" % (save_as, page_number) if save_as else None
            page = self.call("GET", path, save_as=file_name, limit=ROWS_PER_PAGE, **next_page)
            rows += page["items"]
            cursor = page.get("nextCursor")
            page_number += 1
            if not cursor:
                return rows


# ---------------------------------------------------------------- reading answers

def new_id(answer: JsonObject, *names: str) -> str:
    """The id of the thing just made; the answer is the thing itself or holds it under a name."""
    for candidate in (answer, *(answer.get(name) for name in names)):
        if isinstance(candidate, dict) and candidate.get("id"):
            return candidate["id"]
    stop("no id in the answer: " + shorten(answer, SHORT_ERROR))


def id_of_named(rows: list[JsonObject], name: str) -> str | None:
    """The id of the first row with this name, or None."""
    return next((row["id"] for row in rows if row.get("name") == name), None)


def find(value: Any, key: str) -> Any:
    """The first value under `key` at any depth of an answer, or None."""
    if isinstance(value, dict) and key in value:
        return value[key]
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, list):
        children = value
    else:
        children = []
    for child in children:
        found = find(child, key)
        if found is not None:
            return found
    return None
