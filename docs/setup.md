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

Setup is safe to run again: it skips what is there and goes on with a download that stopped. Only one setup can run in a folder at a time. It installs nothing outside this folder, apart from uv's and npm's caches.

Then the tests:

```sh
pipeline/workflow/.venv/bin/python -B -m pytest tests -q
npm run typecheck && npm test
```

## For a full run

One program must answer, in a terminal of its own: the key helper. It holds your Roboflow key; give it from 1Password or
[without it](../tools/keyhelper/README.md#without-1password).

```sh
python3 -I -B tools/keyhelper/keyhelper.py --only roboflow       # with Python directly, not through `uv run`
```

```sh
export KICK3D_KEYHELPER=http://127.0.0.1:8799
python3 tools/setup/check.py                                                            # should say READY
pipeline/workflow/.venv/bin/python -B pipeline/workflows_run/run.py VIDEO --out FOLDER
```

A run (`pipeline/workflows_run/run.py`, and the whole move, `pipeline/whole_move/run.py`) starts its own ViTPose for the joints, from the same
environment and weights. The pose service on port 8782 is another copy, for single steps such as `pipeline/live/joints.py`, and for the whole move if its own
does not start. Start it only for those: `pipeline/workflow/.venv/bin/python -B pipeline/live/vitpose_server.py`.

**READY is about your machine only.** The model ids and Workflow addresses in the code point at the author's private Roboflow workspace. With
your own key, the hosted steps are refused until you have trained your own models, saved the Workflows in your own workspace and put your ids in
the code (the [README](../README.md#running-it) lists where).

## What is installed

| Part | Where | What for | Download | On disk |
|---|---|---|---|---|
| Environment `workflow` | `pipeline/workflow/.venv` | the pipeline, the pose service, the page server, the tests: Roboflow's `inference`, OpenCV, PyTorch, `transformers` | Mac 0.5 GB, Linux 0.6 GB | 1.6 GB |
| Page | `node_modules/`, `app/explorer/` | the web page | small | 0.1 GB |
| Weights `pnlcalib` | `pipeline/autocam/downloads/` | the pitch markings, for the cameras | 0.5 GB | 0.5 GB |
| Weights `vitpose` | `pipeline/vitpose/hf_cache/` | the joints | 3.6 GB | 3.6 GB |
| Weights `vitpose-toes` | `pipeline/vitpose_wholebody/weights/` | the toes | 3.7 GB | 3.7 GB |

The packages are listed once, in `pipeline/workflow/pyproject.toml`, and pinned in the `uv.lock` beside it. To change one, edit the first and run
`uv lock --project pipeline/workflow`. Two lists are kept apart on purpose: `training/exp_unlabelled/`, because its datasets can only be made again
with its exact OpenCV build, and the root's `pyproject.toml`, for the small camera package `pitchcam` and the `uv run` commands of some studies.

Every weight file is checked against its SHA-256 after the download. Later only its size is compared; `setup.py --only-weights --checksums` reads
the files whole and fetches again what is wrong. The addresses, sizes and checksums are in `tools/setup/parts.py`.

**PyTorch on Linux.** With an NVIDIA card (`nvidia-smi` is there) setup installs the CUDA build, about 3 GB more to download. Otherwise
it installs the CPU build. `--torch gpu` or `--torch cpu` decides it yourself. The networks use CUDA, Metal or the CPU, whichever is there.

## The check

`check.py` prints a line for each part and exits with 0 if everything needed for a full run is there, with 1 if not. `--json` prints the same
for a program:

```json
{"ready": false, "missing": ["weights:vitpose"],
 "items": [{"name": "vitpose", "kind": "weights", "needed": true, "ok": false, "detail": "...", "fix": "python3 tools/setup/setup.py"}]}
```

The page and the pose service are listed but not needed: without them the check still says READY, as a run from the command line uses neither.
`--page` makes the page needed. A key helper that is about to stop or has too few calls left for two runs is not READY. Kinds: `program`, `environment`, `page`, `weights`, `service`. `--skip weights --skip service` leaves out what the tests and the page do not
need. The environment counts only if everything a run imports can be imported, which takes some ten seconds. `--checksums` reads all weights instead of comparing sizes. It looks for the key helper at `KICK3D_KEYHELPER` (else port 8799) and for the pose service at `KICK3D_VITPOSE` (else port 8782).

## Docker

One image has everything but weights, videos and keys; `compose.yaml` mounts the first two read-only and passes the key at start. The image is filled by
the same `tools/setup/setup.py`.

```sh
docker compose run --build --rm tests                             # needs nothing else
```

After a `git pull`, build again (`--build`, or `docker compose build`): otherwise Docker goes on with the old image.

A run needs the weights and a video on your machine. Plain Python is enough to fetch them:

```sh
python3 tools/setup/setup.py --only-weights
printf 'Roboflow key: '; read -rs KEY; echo          # typed or pasted, not shown
KICK3D_ROBOFLOW_KEY="$KEY" docker compose up --detach --wait keyhelper; unset KEY
mkdir -p out
docker compose run --rm --no-deps --entrypoint pipeline/workflow/.venv/bin/python pipeline tools/setup/check.py      # should say READY
docker compose run --rm --no-deps pipeline video/CLIP.mp4 --out out/NAME    # reads ./video, writes ./out
docker compose --profile '*' down
```

- `KICK3D_DATA=FOLDER` takes weights and videos from another checkout, and `KICK3D_OUT=FOLDER` writes elsewhere. Colima shares only your home folder:
  output to a folder outside it is lost.
- **Nothing in the containers runs as root.** They run as user 1000. On Linux, if you are another (`id -u`), set `KICK3D_USER="$(id -u):$(id -g)"`
  for the pipeline, so that it can write into `out` and the files are yours.
- **The pipeline's container** starts its own ViTPose, as outside Docker. `--no-deps` leaves the helper that is running, and its key, alone.
- **The pose service**, for single steps: `docker compose up --detach --wait pose`. `KICK3D_POSE_PORT=8792` moves its port on your machine.
- **The key** is handed over as a compose secret, a file that only the helper's user can read. It is not in the image, in `docker inspect`, in Docker's
  file about the container, or in the environment of any process in it. It is in the container's own files (`/run/secrets/roboflow_key`), on Docker's
  disk until the container is removed (`docker compose --profile '*' down`). Whoever may use Docker on your machine can read it there. The helper listens inside the containers' network only. A key helper that runs outside Docker does not answer containers; it refuses them on purpose.
- **What enters the image** is a list of what may (`.dockerignore`), so videos, run outputs and weights lying in the folder stay out. After adding a
  folder or a new kind of file, run `python3 tools/setup/image_files.py`, which writes the list from the files in git; a test fails if it is old. Changed or new
  files of a known kind in a known folder do enter, also before they are in git. So build an image that you will push anywhere from a fresh clone, or with
  `git archive HEAD | docker build --tag kick3d -`.
- **On a Mac** a container cannot use the Apple GPU. ViTPose took 2 to 6 s a picture there and 0.5 s outside Docker, and one to two minutes to load, so use Docker there for the tests and run outside it for real work.
- **NVIDIA card on Linux:** no special base image is needed, as PyTorch's CUDA build brings its libraries. Install the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), write the file below as
  `compose.override.yaml`, and build with `KICK3D_TORCH=gpu docker compose build`. Not tested yet.

```yaml
services:
  pose: {gpus: all}
  pipeline: {gpus: all}
```

## What Mac, Linux and Docker share

| Shared | Different |
|---|---|
| the package list and lock file, `pipeline/workflow/` | PyTorch's build: Metal on a Mac, CPU or CUDA on Linux (`--torch`) |
| the setup command, also in the image and on every pull request | `zxing-cpp` is newer on arm64 Linux, where the pinned one has no package |
| the check command | Docker: uv and Node come from the base images, weights and videos are mounted |
| the weights, their folders and checksums | |
| the tests; recorded numbers may differ by one part in a million of their size, or by 1e-13 near zero, except on the chip they were recorded with (`tests/golden/README.md`) | |

## What was tested where

| | Mac, Apple silicon | Linux |
|---|---|---|
| Setup without weights, all tests, the page | yes, also on every pull request | x86_64 on every pull request; arm64 in Docker |
| ViTPose (a run's own and the service) and the camera networks with their weights | yes, with Metal | arm64 in Docker, on the CPU; the same joints as on the Mac |
| A full run | only on the author's Mac | not yet |
| CUDA | | not yet |

`tools/demo/`, which starts and checks the author's live demo, is for a Mac only.
