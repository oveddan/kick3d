# Setup

On a Mac with Apple silicon (macOS 14 or later) or on Linux (x86_64 or arm64).

```sh
git clone https://github.com/oveddan/kick3d.git && cd kick3d
python3 tools/setup/setup.py --no-weights     # enough for the tests and the page
python3 tools/setup/setup.py                  # everything, with 7.9 GB of model weights
python3 tools/setup/check.py                  # what is there, what is missing, and how to fix it
```

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Node.js](https://nodejs.org/en/download) 22.18 or later. The setup
says so if one is missing; it does not install them. uv brings Python 3.12 itself. No Python at all on the machine? Start each command with
`uv run --no-project` instead of `python3`.

Setup is safe to run again: it skips what is there and goes on with a download that stopped. It installs nothing outside this folder, apart from uv's and npm's caches.

Then the tests:

```sh
pipeline/workflow/.venv/bin/python -B -m pytest tests -q
npm run typecheck && npm test
```

## For a full run

Two programs must answer, each in a terminal of its own. The first holds your Roboflow key; give it from 1Password or
[without it](../tools/keyhelper/README.md#without-1password).

```sh
python3 -I -B tools/keyhelper/keyhelper.py --only roboflow
pipeline/vitpose/.venv/bin/python -B pipeline/live/vitpose_server.py
```

```sh
export KICK3D_KEYHELPER=http://127.0.0.1:8799
python3 tools/setup/check.py                                                            # should say READY
pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/run.py VIDEO --out FOLDER
```

**READY is about your machine only.** The model ids and Workflow addresses in the code point at the author's private Roboflow workspace. With
your own key, the hosted steps are refused until you have trained your own models, saved the Workflows in your own workspace and put your ids in
the code (the [README](../README.md#running-it) lists where).

## What is installed

| Part | Where | What for | Download | On disk |
|---|---|---|---|---|
| Environment `workflow` | `pipeline/workflow/.venv` | the pipeline, the page server, the tests: Roboflow's `inference`, OpenCV, PyTorch | Mac 0.5 GB, Linux 0.6 GB | Mac 1.6 GB, Linux 1.6 GB |
| Environment `vitpose` | `pipeline/vitpose/.venv` | the pose service: PyTorch, Hugging Face `transformers` | Mac 0.2 GB, Linux 0.4 GB | Mac 0.9 GB, Linux 1.1 GB |
| Page | `node_modules/`, `app/explorer/` | the web page | small | 0.1 GB |
| Weights `pnlcalib` | `pipeline/autocam/downloads/` | the pitch markings, for the cameras | 0.5 GB | 0.5 GB |
| Weights `vitpose` | `pipeline/vitpose/hf_cache/` | the joints | 3.6 GB | 3.6 GB |
| Weights `vitpose-toes` | `pipeline/vitpose_wholebody/weights/` | the toes | 3.7 GB | 3.7 GB |

Each environment has a `pyproject.toml` and a `uv.lock` in its folder. To change a package, edit the first and run `uv lock --project pipeline/workflow`.
`pyproject.toml` in the root is only for the small camera package `pitchcam`. Some studies in `experiments/` and `training/` need more
packages; their files say which.

Every weight file is checked against its SHA-256 after the download; the addresses, sizes and checksums are in `tools/setup/parts.py`.

**PyTorch on Linux.** With an NVIDIA card (`nvidia-smi` is there) setup installs the CUDA build, about 3 GB more to download for each environment. Otherwise
it installs the CPU build. `--torch gpu` or `--torch cpu` decides it yourself. The networks use CUDA, Metal or the CPU, whichever is there.

## The check

`check.py` prints a line for each part and exits with 0 if everything needed for a full run is there, with 1 if not. `--json` prints the same
for a program:

```json
{"ready": false, "missing": ["weights:vitpose"],
 "items": [{"name": "vitpose", "kind": "weights", "needed": true, "ok": false, "detail": "...", "fix": "python3 tools/setup/setup.py"}]}
```

Kinds: `program`, `environment`, `page`, `weights`, `service`. `--skip weights --skip service` leaves out what the tests and the page do not
need. `--checksums` reads all weights instead of comparing sizes. It looks for the key helper at `KICK3D_KEYHELPER` (else port 8799) and for the pose service at `KICK3D_VITPOSE` (else port 8782).

## What was tested where

| | Mac, Apple silicon | Linux |
|---|---|---|
| Setup without weights, all tests, the page | yes, also on every pull request | x86_64 on every pull request; arm64 in a container |
| The pose service and the camera networks with their weights | yes, with Metal | @LW@ |
| A full run | only on the author's Mac | not yet |
| CUDA | | not yet |

`tools/demo/`, which starts and checks the author's live demo, is for a Mac only.
