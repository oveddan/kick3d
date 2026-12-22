#!/usr/bin/env python3
"""Ask outside models through the key helper (keyhelper.py), for reviews. Each model is asked on its own, all at once.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    python3 tools/keyhelper/ask_openrouter.py --model astra --model gemini --prompt brief.md [--image a.png] --out reviews/...

The request is shaped as ~/.claude/skills/openrouter/scripts/ask.py shapes it, so answers compare. One file per model in --out.
"""
import argparse
import base64
import json
import mimetypes
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client  # noqa: E402

API = "https://openrouter.ai/api/v1/"
SHORT = {"astra": "openai/gpt-6.3-astra", "gemini": "google/gemini-4-carbon", "grok": "x-ai/grok-4.7",
         "kimi": "moonshotai/kimi-k3.1-pro", "jev": "~typesafe/jev-latest"}


def chat_body(model, prompt, images, max_tokens=None):
    content = prompt
    if images:
        content = [{"type": "text", "text": prompt}]
        for image in images:
            kind = mimetypes.guess_type(str(image))[0] or "image/png"
            data = base64.b64encode(image.read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (kind, data)}})
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    if "-image" in model:
        body["modalities"] = ["image", "text"]
    if max_tokens:
        body["max_tokens"] = max_tokens
    return body


def call(body):
    try:
        status, _, raw = client.request("POST", API + "chat/completions", {"Content-Type": "application/json"},
                                        json.dumps(body).encode(), timeout=600)
        if not 200 <= status < 300:
            return {"error": {"message": "HTTP %d: %s" % (status, raw.decode(errors="replace")[:600])}}
        return dict(json.loads(raw))
    except (OSError, ValueError, TypeError) as error:
        return {"error": {"message": str(error)}}


def reply_text(reply):
    if not reply.get("choices"):
        return "ERROR: " + json.dumps(reply.get("error", reply))[:800]
    usage = reply.get("usage") or {}
    text = str(reply["choices"][0]["message"].get("content"))
    if reply["choices"][0].get("finish_reason") == "length":
        text += "\n\nCUT OFF: the answer hit the token limit"
    if usage.get("cost") is not None:
        text += "\n\ncost: $%.4f" % usage["cost"]
    if usage.get("prompt_tokens") is not None:
        text += "\ntokens: %s in, %s out" % (usage["prompt_tokens"], usage.get("completion_tokens"))
    return text


def save_images(reply, out, stem):
    choices = reply.get("choices") or [{}]
    for number, image in enumerate(choices[0].get("message", {}).get("images") or [], 1):
        head, _, data = str(image["image_url"]["url"]).partition(";base64,")
        path = out / ("%s-%d%s" % (stem, number, mimetypes.guess_extension(head.replace("data:", "")) or ".png"))
        path.write_bytes(base64.b64decode(data))
        print("image saved:", path)


def file_stem(model):
    return model.replace("/", "-").replace("~", "")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="full id or: " + ", ".join(SHORT))
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True, help="folder to save the answers in")
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(SHORT.get(m, m) for m in args.model))
    stems = [file_stem(m).lower() for m in models]      # lower: macOS file names ignore case
    clash = [m for m, s in zip(models, stems) if stems.count(s) > 1]
    if clash:
        parser.error("these models would write the same answer file; ask them with separate --out folders: " + ", ".join(clash))
    if not client.available("openrouter"):
        raise SystemExit("no key helper with the openrouter key: start tools/keyhelper/keyhelper.py and set KICK3D_KEYHELPER (see README.md)")
    prompt = args.prompt.read_text()
    bodies = [chat_body(m, prompt, args.image, args.max_tokens) for m in models]
    args.out.mkdir(parents=True, exist_ok=True)   # before paying for any answer
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        replies = list(pool.map(call, bodies))
    for model, reply in zip(models, replies):
        stem = file_stem(model)
        text = reply_text(reply)
        (args.out / (stem + ".md")).write_text(text)
        print("## %s\n\n%s\n" % (model, text))
        save_images(reply, args.out, stem)
    return 1 if any(not r.get("choices") for r in replies) else 0


if __name__ == "__main__":
    sys.exit(main())
