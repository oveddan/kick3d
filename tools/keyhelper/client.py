"""Talk to keyhelper.py. Standard library only. Set KICK3D_KEYHELPER=http://127.0.0.1:8799 to use it.

    available(service=None) -> bool       # service: openrouter, roboflow or fal; name it, so that a key the helper lacks is noticed
    request(method, url, headers=None, body=None, timeout=120) -> (status, headers, body_bytes)

request() returns the service's own status, 3xx and errors included (redirects are not followed). The helper's session limit comes back as
status 429 with the header x-keyhelper-error. Anything else that goes wrong raises KeyHelperError (an OSError); .refused is True when
nothing was sent to the service.
"""
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

ENV = "KICK3D_KEYHELPER"
_ANSWERS = {}      # helper address -> the services it holds keys for, or None when nothing answers
_TOLD = set()


class KeyHelperError(OSError):
    def __init__(self, message, refused=False):
        OSError.__init__(self, message)
        self.refused = refused


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# no proxy: a request for this machine must stay on it
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def _base():
    """The helper's address from the environment, or None. Only this machine is accepted."""
    parts = urllib.parse.urlsplit(os.environ.get(ENV, "").strip())
    try:
        port = parts.port
    except ValueError:
        return None
    if parts.scheme != "http" or not port or parts.netloc not in ("127.0.0.1:%d" % port, "localhost:%d" % port):
        return None
    return "http://" + parts.netloc


def _call(path, data=None, timeout=5):
    base = _base()
    if base is None:
        raise KeyHelperError("%s is not set to http://127.0.0.1:PORT" % ENV, True)
    request = urllib.request.Request(base + path, data, {"X-Keyhelper": "1", "Content-Type": "application/json"})
    with _OPENER.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def status():
    return _call("/status")


def available(service=None):
    """True if KICK3D_KEYHELPER is set, a helper answers there and, when a service is named, it holds that service's key.
    Asked once per process, so a script never changes its mind halfway."""
    value = os.environ.get(ENV)
    if not value:
        return False
    if value not in _ANSWERS:
        try:
            answer = status()
            _ANSWERS[value] = {s for s, about in answer["services"].items() if about["available"]} if answer["keyhelper"] == 1 else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            _ANSWERS[value] = None
        if _ANSWERS[value] is None:
            print("%s is set but no key helper answers there; going on without it" % ENV, file=sys.stderr, flush=True)
    held = _ANSWERS[value]
    if held is None:
        return False
    if service is None or service in held:
        return True
    if (value, service) not in _TOLD:
        _TOLD.add((value, service))
        print("the key helper does not hold the %s key; going on without it" % service, file=sys.stderr, flush=True)
    return False


def request(method, url, headers=None, body=None, timeout=120):
    ask = {"method": method, "url": url, "headers": dict(headers or {}), "timeout": timeout}
    if body is not None:
        ask["body_b64"] = base64.b64encode(body).decode()
    try:
        answer = _call("/forward", json.dumps(ask).encode(), timeout=min(timeout, 600) + 30)
    except urllib.error.HTTPError as error:
        raw = error.read()
        if error.code == 429:
            return 429, {"x-keyhelper-error": "1"}, raw
        try:
            message = str(json.loads(raw)["error"])
        except (ValueError, KeyError, TypeError):
            message = "HTTP %d" % error.code
        raise KeyHelperError("key helper: " + message, error.code not in (502, 504))
    except KeyHelperError:
        raise
    except (OSError, ValueError) as error:
        raise KeyHelperError("key helper did not answer: %s" % error)
    return answer["status"], answer["headers"], base64.b64decode(answer["body_b64"])
