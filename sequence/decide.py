"""Decision-model step before marking (OpenRouter POST /api/v1/decisions, docs: https://openrouter.ai/docs/api-reference/decisions.md and
https://openrouter.ai/docs/guides/community/multimodal-decisions.md; the request and answer shapes below are the documented ones).
Request: {"model", "state": [text, {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}], "questions": {key: {"type", "instructions", "criteria"}}}.
Answers: noul -> {"type": "noul", "noul": p, "confidence"}; choice -> {"type": "choice", "choice", "probabilities", "confidence"};
score -> {"type": "score", "score", "legend"?, "probabilities": {"0": p, ...}}; box -> {"type": "box", "box": {top, bottom, left, right}} (fractions);
a declined question -> {"type": "refusal"}. noul/choice/score are served everywhere; box only by TypeSafe Jev, so box is a separate request (a request
succeeds or fails as a whole). Jev reads PNG/JPEG of 256-1568 px a side: the 1100 px crops fit.
One request per crop and model (noul/choice/score batched), the upright crop as an inline image_url part of `state`.
Models: typesafe/jev-1.16 (primary, also the `box` question), google/gemini-decision-2, openai/gpt-6-luna-decisions.
Never blocks marking: every failure is logged to decisions_errors.log and the run carries on. Only HTTP 400 (a format problem) is remembered as failed
(a .failed marker, not retried); timeouts, 402 and 5xx are retried in-process a few times and else left for a rerun.
The wording is neutral: no joint positions, no expected answers."""
import base64, json, re, time
from pathlib import Path

DMODELS = {"jev": "typesafe/jev-1.16", "gemdec": "google/gemini-decision-2", "luna": "openai/gpt-6-luna-decisions"}
LEG = ["kick_hip", "kick_knee", "kick_ank", "kick_toe", "trail_hip", "trail_knee", "trail_ank", "trail_toe"]
LEGWORDS = {"kick_hip": "hip joint of the kicking leg (the leg that swings up to strike the ball)", "kick_knee": "knee of the kicking leg",
            "kick_ank": "ankle of the kicking leg", "kick_toe": "tip of the boot of the kicking leg", "trail_hip": "hip joint of the other (trailing) leg",
            "trail_knee": "knee of the trailing leg", "trail_ank": "ankle of the trailing leg", "trail_toe": "tip of the boot of the trailing leg"}
CHOICES = [("visible", "The point can be seen in the image."), ("hidden", "The point is hidden behind another person or body part inside the image."),
           ("out_of_frame", "The point is outside the image.")]
USABLE = ["Not usable: the player is missing or mostly hidden", "Poor: many body points cannot be located", "Fair: some body points are unclear",
          "Good: most body points can be located", "Very good: all body points can be located"]
SKIP_P = 0.1          # a model says "he is not in it" with probability > 0.9, i.e. P(present) < 0.1
SKIP_MODELS = 2       # ... and at least this many models agree: only then is the crop not marked
HIDDEN_GAIN = 1.0     # sigma factor for a leg joint = 1 + HIDDEN_GAIN * mean over models of P(hidden or out_of_frame)   (see README.md)
PLAYER = "the player in the dark navy kit (number 10) who is about to perform or is performing a bicycle kick"


def questions(rev=False):
    ch = list(CHOICES)[::-1] if rev else list(CHOICES)
    lv = USABLE[::-1] if rev else USABLE
    q = {"player_present": {"type": "noul", "instructions": f"Is {PLAYER} visible in this image?"},
         "whole_body_inside": {"type": "noul", "instructions": f"Is the whole body of {PLAYER}, from head to boots, inside this image?"},
         "defender_covers_kick_leg": {"type": "noul", "instructions": f"Is another player covering the kicking leg of {PLAYER}?"},
         "defender_covers_trail_leg": {"type": "noul", "instructions": f"Is another player covering the trailing leg (the leg that does not strike the ball) of {PLAYER}?"},
         "defender_covers_hips": {"type": "noul", "instructions": f"Is another player covering the hips of {PLAYER}?"},
         "heavy_blur_kick_foot": {"type": "noul", "instructions": f"Is the boot of the kicking foot of {PLAYER} heavily blurred by motion?"}}
    for j in LEG:
        q[f"leg_{j}"] = {"type": "choice", "instructions": f"For {PLAYER}: where is the {LEGWORDS[j]}?", "criteria": dict(ch)}
    q["usable"] = {"type": "score", "instructions": f"How well can the joints of {PLAYER} be located in this image?", "criteria": lv}
    return q


def box_questions():
    return {"player_box": {"type": "box", "instructions": f"The box around {PLAYER} in this image, including his arms, legs and boots."}}


def request_body(model_id, image, rev=False, kind="main"):
    data = base64.b64encode(Path(image).read_bytes()).decode()
    return {"model": model_id, "state": ["A crop from a soccer broadcast replay frame.", {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}],
            "questions": box_questions() if kind == "box" else questions(rev)}


def prob_true(a):
    """Probability that a noul answer is true: the documented field `noul`. None for a refusal, a missing key or an unexpected shape (never a guess)."""
    if isinstance(a, dict) and a.get("type") == "noul" and isinstance(a.get("noul"), (int, float)): return float(a["noul"])
    return None


def summarise(resp, rev=False):
    """Plain numbers from a documented decisions response; None where an answer is missing, refused or of an unexpected shape."""
    ans = resp.get("answers") or {}
    out = {"noul": {}, "leg": {}, "usable": None, "usable_probs": None, "box": None, "unexpected": []}
    for k, a in ans.items():
        t = a.get("type") if isinstance(a, dict) else None
        if t == "refusal": out["unexpected"].append(f"{k}: refusal"); continue
        if k in ("player_present", "whole_body_inside", "heavy_blur_kick_foot") or k.startswith("defender_"):
            out["noul"][k] = prob_true(a)
            if out["noul"][k] is None: out["unexpected"].append(f"{k}: {t}")
        elif k.startswith("leg_") and t == "choice" and isinstance(a.get("probabilities"), dict):
            out["leg"][k[4:]] = {c: float(p) for c, p in a["probabilities"].items() if isinstance(p, (int, float))}
        elif k == "usable" and t == "score" and isinstance(a.get("probabilities"), dict):
            pr = {int(i): float(p) for i, p in a["probabilities"].items() if str(i).isdigit()}
            if rev: pr = {len(USABLE) - 1 - i: p for i, p in pr.items()}   # levels were listed in reverse order
            out["usable_probs"] = pr
            out["usable"] = (sum(i * p for i, p in pr.items()) / max(sum(pr.values()), 1e-9)) if pr else None
        elif k == "player_box" and t == "box" and isinstance(a.get("box"), dict) and all(isinstance(a["box"].get(s), (int, float)) for s in ("top", "bottom", "left", "right")):
            out["box"] = {s: float(a["box"][s]) for s in ("top", "bottom", "left", "right")}
        else: out["unexpected"].append(f"{k}: {t}")
    return out


def present_probs(raw_dir, v, k):
    """{model: P(player present)} from saved decision files for crop (v, k), original option order only."""
    out = {}
    for m in DMODELS:
        f = Path(raw_dir) / f"{m}__{v}__{k:+d}__fwd.json"
        if f.exists():
            p = json.load(open(f)).get("summary", {}).get("noul", {}).get("player_present")
            if p is not None: out[m] = p
    return out


def skipped(raw_dir, crops):
    """crops: iterable of (view, offset). A crop is skipped only if >= SKIP_MODELS models give P(present) < SKIP_P."""
    res = {}
    for v, k in crops:
        pp = present_probs(raw_dir, v, k)
        low = {m: p for m, p in pp.items() if p < SKIP_P}
        if len(low) >= SKIP_MODELS: res[f"{v}{k:+d}"] = {"view": v, "offset": k, "p_present": pp}
    return res


def hidden_factors(raw_dir, models=None):
    """{(view, offset, joint): sigma factor} from the saved decisions (original option order)."""
    acc = {}
    for f in Path(raw_dir).glob("*__fwd.json"):
        m, v, k, _ = f.stem.split("__")
        if models and m not in models: continue
        for j, pr in json.load(open(f)).get("summary", {}).get("leg", {}).items():
            acc.setdefault((v, int(k), j), []).append(pr.get("hidden", 0.0) + pr.get("out_of_frame", 0.0))
    return {key: 1.0 + HIDDEN_GAIN * float(sum(x) / len(x)) for key, x in acc.items()}
