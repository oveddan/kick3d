# Start and check the live page

Three scripts, run from the project folder. They were written for the author's machine: they need the Python environment, the videos and the
Roboflow workspace that the root README describes as not included.

| Script | What it does |
|---|---|
| `python3 tools/demo/start.py --helper-port 8797` | checks the key helper, builds the page if it is out of date, starts the pose service and the page server if they are not up, and prints what to open. Safe to run twice. `--restart` starts both again, which ends a run that is going; `--no-build` skips the build. Its logs are in `tools/demo/logs/` |
| `python3 tools/demo/preflight.py --helper-port 8797` | one line a check, `ok` or what to do about it, then `READY` or `NOT READY`. Changes nothing. `--paid-check` also makes one small paid call; `--stored-runs ID ID` names the stored runs that should open |
| `python3 tools/demo/rehearse.py` | puts a clip through the page server as the page does, and says when each part arrived. It costs the same calls as any run, and refuses to start while the server has a run going |

The key helper is started by hand, in a terminal of its own, because it asks for 1Password. `tools/keyhelper/README.md` says how; the scripts
need only its Roboflow key (`--only roboflow`).

## What `rehearse.py` reports

- `NOT READY`: the run failed or took longer than `--timeout` (300 s), there is no 3D body, or the whole move was refused.
- `WARNING`, still ready: ball speed not shown, joints missing, a limb of impossible length, goalkeeper missing or late, or the kick later than
  120 s. The limits are at the top of the script.
- `--from-run ID` reads a stored run of `app/explorer/runs/` instead. It is free and starts nothing.
