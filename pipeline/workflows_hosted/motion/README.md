# The moving sequence and the ball in 3D, as Roboflow Workflows

Runs hosted, as five Workflows that `run.py` calls in turn. The maths takes numbers only and always gets the whole window in one request; only pictures are sent in parts.

| Workflow | In | Out |
|---|---|---|
| `kick3d-motion-joints` | pictures cut round the kicker | everybody seen, from our RF-DETR Pose, no toes (mode `hosted` only) |
| `kick3d-motion` | joints or people, cameras, clock | the moving 3D body, and where to look for the ball |
| `kick3d-ball-pictures` | pictures cut round the ball's place | ball outlines: our detector, SAM 3 where it finds nothing |
| `kick3d-ball` | outlines, cameras, the motion | ball at contact, launch speed, where to look for streaks |
| `kick3d-ball-streaks` | pictures and the flight so far | ball centres from the pixels |

Two modes: `joints` (the laptop's ViTPose joints with toes go in) and `hosted` (RF-DETR Pose, no toes).
Still from the laptop in both: the cameras of every picture, the clock, contact frames, the kicker's box, the choice of pictures and the cutting of them. Mode `joints` also gets the 3D body at contact.

    python3 -B pipeline/workflows_hosted/motion/build.py                                    # writes the five JSON files
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/motion/laptop.py vitpose         # inputs and the laptop's answer (needs the ViTPose service)
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/motion/run.py joints|hosted [clip ...] [--again]
    pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/motion/compare.py                # every table, from what is stored

Limit found (`probe.py`, `out/probe.jsonl`): 14.7 MB of JPEG in a request passes and 16.2 MB is refused with HTTP 413, so about 20 MB with base64. 100 pictures in one request took 26 to 29 s.
