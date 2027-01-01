# Session key helper

Approve the 1Password prompts once at the start of a work session, or give the keys once without 1Password (below). After that, scripts call OpenRouter, Roboflow and fal through a small
local program, with no further prompts. The program holds the keys in memory and adds them to each request itself.

## The trade-off

While it runs, **any program running as your user on this machine can make calls on these keys, within the limits below.** The helper has no
command that hands out a key, but that is not a guarantee that a key can never be read:

- Keys are removed from every answer in their raw, URL-encoded and base64 forms. If an allowed service echoed a key in some other encoding
  (hex, for example), the helper would not notice and the caller would see it.
- The limits count calls, not money. One model call can cost far more than another, so set a spending limit at each provider too.
- The helper never writes the keys to disk, logs, environment variables or command lines. It blocks debuggers from
  attaching to it. None of this protects against an administrator, or against something that edits these files before you next start the helper.
- When the helper is not running, another program could listen on its port and receive what the scripts send (pictures and prompts, not keys).
- Stop it when you are done.

## Name your keys

The helper reads the keys with the 1Password command line tool (`op`, looked for at `/opt/homebrew/bin/op`, `/usr/local/bin/op` and `/usr/bin/op`). No account, vault or item name is
in the code. Set these before you start it; a service whose variables are unset is reported as unavailable, and the others still work.

| Variable | What it holds |
|---|---|
| `KICK3D_OP_OPENROUTER_REFERENCE` | the secret reference of the OpenRouter key, as `op read` takes it: `op://<vault>/<item>/<field>` |
| `KICK3D_OP_OPENROUTER_ACCOUNT` | the 1Password account it is in |
| `KICK3D_OP_ROBOFLOW_ITEM` | the name of the item with the Roboflow key, in its first concealed field |
| `KICK3D_OP_ROBOFLOW_ACCOUNT` | the 1Password account it is in |
| `KICK3D_OP_FAL_ITEM` | the name of the item with the fal key, in a field named `credential` |
| `KICK3D_OP_FAL_ACCOUNT` | the 1Password account it is in |

The scripts that can read a key without the helper (`run_sam3d.py`, `seg_mask.py`, `training/dataset/upload_roboflow.py`) use the same variables.

## Without 1Password

Give the helper the key itself when you start it. A full run needs only the Roboflow one. 1Password is not asked for a key given this way.
Over standard input it is in no program's start-up environment and in no file:

```sh
printf 'Roboflow key: '; read -rs KEY; echo          # typed or pasted, not shown, not in the shell's history
printf '%s\n' "$KEY" | python3 -I -B tools/keyhelper/keyhelper.py --only roboflow --key-file roboflow=-
unset KEY                                            # after the helper has stopped
```

`--key-file roboflow=PATH` reads it from a file instead, as `compose.yaml` does. The helper also takes the variables `KICK3D_ROBOFLOW_KEY`,
`KICK3D_OPENROUTER_KEY` and `KICK3D_FAL_KEY`. It drops them from its environment at once, but the system keeps a copy of what a program was started with:

- On a Mac, another program of your user can read it while the helper runs (`ps -E`).
- On Linux the helper closes `/proc/PID/environ` to other programs of your user. It stays readable for root, and so for every root process of a container;
  if the system refuses to close it, in which case the helper prints a WARNING; and in the parent, if something else started the helper, such as
  `uv run`: the parent keeps its own copy. So start it with Python directly.

Do not `export` such a variable or put it in a shell start-up file: then every program started from there gets the key.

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
`--cap-fal 1500`, `--cap-cloud-job-starts 5` (Roboflow Cloud Jobs started, counted apart from the calls). A key that cannot be read is named at start; the other services still work.

## Using it

| Script | With `KICK3D_KEYHELPER` set and a helper answering |
|---|---|
| `experiments/body/baseline/sam3d/run_sam3d.py`, `pipeline/ronaldo/auto/run_body.py` | fal calls go through the helper; result files and uploads to fal's CDN stay direct, without a key |
| `experiments/body/baseline/sam3d/seg_mask.py`, `pipeline/ronaldo/auto/seg_all.py` | Roboflow calls go through the helper |
| `tools/keyhelper/ask_openrouter.py` | outside-model reviews: `--model ID` (repeatable) `--prompt FILE [--image FILE] --out DIR [--max-tokens N]` |
| `pipeline/step1/pick/label_shots.py` | OpenRouter calls go through the helper |
| `training/exp_unlabelled/upload.py`, `evaluate.py` | the Roboflow Python SDK, through the helper (next section). They never read a key themselves |

Without the variable the scripts read their keys with `op` as before. If it is set but nothing answers, they say so and do the same, which
means a 1Password prompt. The fal and Roboflow scripts also do that when the helper is running without their key; `label_shots.py` stops with
an error instead, and `ask_openrouter.py` always needs the helper. The scripts' cost caps, dry runs and resume are unchanged.

**Start-up messages may still mention 1Password** ("1Password via local `op` once"), even when the helper is used and no prompt will come.

## The Roboflow Python SDK

```python
import roboflow_sdk                              # tools/keyhelper must be on sys.path
roboflow, rfapi, KEY = roboflow_sdk.load()       # before anything else imports roboflow
workspace = roboflow.Roboflow(api_key=KEY).workspace()
```

- The SDK takes its addresses from environment variables (`API_URL`, `SERVERLESS_URL`, ...) when it is imported. `load()` points them at
  `http://127.0.0.1:PORT/sdk/<real host>` and adds the `X-Keyhelper` header to calls to the helper only. `KEY` is a placeholder. The helper drops it and sends the
  real key as an `Authorization` header, never in an address.
- Allowed (`SDK_CALLS` in `keyhelper.py`; whole path and method must match): key check, workspace info, create project, and **only for projects named
  `unlabelled-exp-a...` or `unlabelled-exp-b...`**: project and picture info, picture, annotation and zip upload, generate, version info, COCO export, training recipe,
  list, get and start trainings, and asking the trained models. For another project, change `_P`.
- Also allowed, for `inference_sdk.webrtc` (`pipeline/workflows_hosted/video/`): asking for Roboflow's relay addresses, and starting a session that sends one video file through a
  Workflow given inline. **A session counts as one call but is billed by time**, so it must carry a `processing_timeout` of at most 3600 s and cannot name another plan or region.
  The answer with the relay addresses holds their own short-lived login, which the caller needs. The video itself goes straight to Roboflow, without the key.
- Refused: everything else, including deleting, cancelling, keys, members and billing.
- A project can be created only as `Private` and with one of those names (the helper reads the body of that one call). Other bodies are not read: epochs, model type
  and version settings are not limited.
- **Creating a project and starting a training are allowed, and a training spends credits.** The helper does not ask; the scripts want `--go`.
- Answers are scrubbed as usual and come back without a `Location`. Zip uploads and export downloads use Roboflow's signed addresses directly, without the key.
- These calls count towards the Roboflow limit and are logged like the others. A running helper does not have a change until it is restarted.

## Limits

- Calls per session: openrouter 300, roboflow 3000, fal 1500 (one fal picture takes several calls because the script polls). Over the limit the
  helper answers 429. A limit reached while a fal job is being polled loses that job's answer, though it may be billed: restart with a higher one.
- Only https, only these hosts and paths (edit `HOSTS` and `PATHS` in `keyhelper.py` to add one):
  `openrouter.ai` `/api/v1/{chat/completions,decisions,models,generation}`, `serverless.roboflow.com` `/sam3/` and two public pitch models,
  `queue.fal.run` `/fal-ai/`, `rest.alpha.fal.ai` `/storage/upload/initiate`.
- The Roboflow SDK has its own list, above.
- Redirects are never followed. Only `Content-Type`, `Accept`, `User-Agent` and `X-Title` headers are passed on.
- Upstream timeout 120 s by default, 600 s at most, for the whole call from connecting to the last byte. After that the helper answers 504.
- An answer that ends early is a 502, not a success. (An answer with neither a length nor chunks cannot be checked.) After a 502 or 504 the
  service may still have done the work and billed it.
- Web pages are refused: the request needs `X-Keyhelper: 1` and (except under `/sdk/`) `Content-Type: application/json`, no `Origin` or `Referer`, and a local `Host`.
- Log: `tools/keyhelper/log/helper-<start time>.log` has time, service, method, host and path (no query), status and byte counts.

## Rehearsal

```sh
python3 -I -B tools/keyhelper/rehearse.py
```

The wired scripts need numpy and cv2: if this Python lacks them, `.venv` or `training/exp_unlabelled/.venv` is used (or name one with `--script-python`). The SDK part
runs the real SDK from `training/exp_unlabelled/.venv` and is skipped, with a message, if that is missing.

Fake `op`, fake keys, fake upstream on 127.0.0.1, so it says nothing about the real services. It uses other ports than a running helper and does
not touch it. `--work` must name a folder that does not exist yet. The last check fails if anything else writes in `experiments/body/baseline/sam3d` or
`pipeline/ronaldo/auto` meanwhile; it names the files. `label_shots.py` is skipped, with a message, if the openrouter skill is not installed.
