# Session key helper

Approve the 1Password prompts once at the start of a work session. After that, scripts call OpenRouter, Roboflow and fal through a small
local program, with no further prompts. The program holds the keys in memory and adds them to each request itself.

## The trade-off

While it runs, **any program running as your user on this Mac can make calls on these keys, within the limits below.** The helper has no
command that hands out a key, but that is not a guarantee that a key can never be read:

- Keys are removed from every answer in their raw, URL-encoded and base64 forms. If an allowed service echoed a key in some other encoding
  (hex, for example), the helper would not notice and the caller would see it.
- The limits count calls, not money. One model call can cost far more than another, so set a spending limit at each provider too.
- The keys are never written to disk, logs, environment variables or command lines. The helper blocks debuggers from
  attaching to it. None of this protects against an administrator, or against something that edits these files before you next start the helper.
- When the helper is not running, another program could listen on its port and receive what the scripts send (pictures and prompts, not keys).
- Stop it when you are done.

## Start, check, stop

From the project root, in your own terminal tab (approve the prompts there):

```sh
python3 -I -B tools/keyhelper/keyhelper.py
```

In the shell that runs the scripts:

```sh
export KICK3D_KEYHELPER=http://127.0.0.1:8799
curl -s -H 'X-Keyhelper: 1' -H 'Content-Type: application/json' http://127.0.0.1:8799/status          # services, calls made, seconds left
curl -s -X POST -H 'X-Keyhelper: 1' -H 'Content-Type: application/json' http://127.0.0.1:8799/stop    # or Ctrl-C in its tab
```

Options: `--only openrouter,roboflow,fal`, `--port 8799`, `--ttl-hours 8` (at most 24), `--cap-openrouter 300`, `--cap-roboflow 3000`,
`--cap-fal 1500`. A key that cannot be read is named at start; the other services still work.

## Using it

| Script | With `KICK3D_KEYHELPER` set and a helper answering |
|---|---|
| `baseline/sam3d/run_sam3d.py`, `ronaldo/auto/run_body.py` | fal calls go through the helper; result files and uploads to fal's CDN stay direct, without a key |
| `baseline/sam3d/seg_mask.py`, `ronaldo/auto/seg_all.py` | Roboflow calls go through the helper |
| `tools/keyhelper/ask_openrouter.py` | outside-model reviews: `--model ID` (repeatable) `--prompt FILE [--image FILE] --out DIR [--max-tokens N]` |
| `step1/pick/label_shots.py` | OpenRouter calls go through the helper |

Without the variable the scripts read their keys with `op` as before. If it is set but nothing answers, they say so and do the same, which
means a 1Password prompt. The fal and Roboflow scripts also do that when the helper is running without their key; `label_shots.py` stops with
an error instead, and `ask_openrouter.py` always needs the helper. The scripts' cost caps, dry runs and resume are unchanged.

**Start-up messages may still mention 1Password** ("1Password via local `op` once"), even when the helper is used and no prompt will come.

## Limits

- Calls per session: openrouter 300, roboflow 3000, fal 1500 (one fal picture takes several calls because the script polls). Over the limit the
  helper answers 429. A limit reached while a fal job is being polled loses that job's answer, though it may be billed: restart with a higher one.
- Only https, only these hosts and paths (edit `HOSTS` and `PATHS` in `keyhelper.py` to add one):
  `openrouter.ai` `/api/v1/{chat/completions,decisions,models,generation}`, `serverless.roboflow.com` `/sam3/`,
  `queue.fal.run` `/fal-ai/`, `rest.alpha.fal.ai` `/storage/upload/initiate`.
- Redirects are never followed. Only `Content-Type`, `Accept`, `User-Agent` and `X-Title` headers are passed on.
- Upstream timeout 120 s by default, 600 s at most, for the whole call from connecting to the last byte. After that the helper answers 504.
- An answer that ends early is a 502, not a success. (An answer with neither a length nor chunks cannot be checked.) After a 502 or 504 the
  service may still have done the work and billed it.
- Web pages are refused: the request needs `X-Keyhelper: 1` and `Content-Type: application/json`, no `Origin` or `Referer`, and a local `Host`.
- Log: `tools/keyhelper/log/helper-<start time>.log` has time, service, method, host and path (no query), status and byte counts.

## Rehearsal

```sh
uv run -q --with numpy --with opencv-python-headless python -B tools/keyhelper/rehearse.py
```

Fake `op`, fake keys, fake upstream on 127.0.0.1, so it says nothing about the real services. It uses other ports than a running helper and does
not touch it. `--work` must name a folder that does not exist yet. The last check fails if anything else writes in `baseline/sam3d` or
`ronaldo/auto` meanwhile; it names the files. `label_shots.py` is skipped, with a message, if the openrouter skill is not installed.
