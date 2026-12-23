"""Calls to outside models through the session key helper (tools/keyhelper). Counts the cost of every call."""
import base64
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "tools" / "keyhelper"))
import client  # noqa: E402
import cv2  # noqa: E402

API = "https://openrouter.ai/api/v1/"
CHAT, DECIDER = "google/gemini-4-argon", "google/gemini-decision-2"


class ModelError(Exception):
    pass


def jpeg(picture, quality=88):
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data.tobytes()).decode()}}


class Models:
    def __init__(self, cap_usd, log=None):
        self.cap, self.log, self.spent, self.calls, self.lock = cap_usd, log, 0.0, 0, threading.Lock()
        if not client.available("openrouter"):
            raise SystemExit("no key helper with the openrouter key: set KICK3D_KEYHELPER (see tools/keyhelper/README.md)")

    def _post(self, path, body, tag, timeout):
        with self.lock:
            if self.spent >= self.cap:
                raise ModelError("cost cap $%.2f reached" % self.cap)
            self.calls += 1
        t = time.time()
        status, _, raw = client.request("POST", API + path, {"Content-Type": "application/json"}, json.dumps(body).encode(), timeout=timeout)
        if not 200 <= status < 300:
            raise ModelError("HTTP %d from %s: %s" % (status, path, raw.decode(errors="replace")[:200]))
        reply = json.loads(raw)
        usage = reply.get("usage") or {}
        with self.lock:
            self.spent += float(usage.get("cost") or 0)
            if self.log:
                with open(self.log, "a") as f:
                    f.write(json.dumps({"tag": tag, "seconds": round(time.time() - t, 2), "cost": usage.get("cost"), "usage": usage}) + "\n")
        return reply

    def ask(self, prompt, pictures, tag, check, max_tokens=8000, tries=2, timeout=90, **extra):
        """JSON answer of the chat model, passed through `check` (which raises ValueError on a bad one)."""
        body = {"model": CHAT, "temperature": 0, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}] + [jpeg(p) for p in pictures]}], **extra}
        for k in range(tries):
            try:
                reply = self._post("chat/completions", body, tag, timeout)
                if not reply.get("choices"):
                    raise ModelError(json.dumps(reply.get("error"))[:200])
                return check(json.loads(re.search(r"\{.*\}", str(reply["choices"][0]["message"].get("content")), re.S).group(0)))
            except (ModelError, OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                if k == tries - 1:
                    raise ModelError("%s: %s" % (tag, str(error)[:300]))

    def decide(self, state, questions, tag, tries=2, timeout=90):
        """{question key: probability of yes, or None if it was declined}."""
        body = {"model": DECIDER, "state": state, "questions": {k: {"type": "noul", "instructions": q} for k, q in questions.items()}}
        for k in range(tries):
            try:
                answers = self._post("decisions", body, tag, timeout).get("answers") or {}
                return {q: a.get("noul") if isinstance(a, dict) and a.get("type") == "noul" else None for q, a in ((q, answers.get(q)) for q in questions)}
            except (ModelError, OSError, ValueError) as error:
                if k == tries - 1:
                    raise ModelError("%s: %s" % (tag, str(error)[:300]))
