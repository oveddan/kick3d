# Ronaldo overhead kick: 2D pose test set

**Private.** The pictures are crops of broadcast TV footage (Juventus v Real Madrid, 2018). Keep them on this machine. They are
ignored by git, except the label check sheets in `checks/`. Do not upload them or share them.

## What this is

There are 61 cropped pictures of one player, Cristiano Ronaldo (teal kit, number 7), during and around his overhead kick. Each
picture has 16 joints placed by hand. The set is for **testing** a 2D pose model on unusual poses (upside down, horizontal in the
air, lying on the grass), not for training one.

`test/` uses the Roboflow COCO layout (`_annotations.coco.json` plus the pictures). It has one category, `player`. Each picture
entry also records its shot, its video frame, the crop box in the full frame, and the player's height in px.

| shot | pictures | what it shows | ball contact |
|---|---|---|---|
| live (wide, live play) | 8 | run-up, jump, kick, fall, getting up | about frame 431 |
| highwide (high wide replay) | 4 | jump to landing | about 1174-1176 |
| tight (tight follow replay) | 4 | getting up only (the kick is too blurred) | about 1744 |
| side (slow-motion side close-up) | 21 | jump, upside down, contact, fall | 2704 |
| low (low, behind the goal) | 4 | around contact | about 2921 |
| pitch (pitch-level replay) | 2 | in the air | about 3160 |
| celebration (run to the corner) | 18 | ordinary upright running | none |

The replay from behind the far goal (frames 1228-1514) is not used: he is about 100 px tall there, and blurred.

**The kick is struck with his right foot.** In the side close-up (frames 2700-2705), the foot that meets the ball belongs to the
upper leg. His chest faces the camera and his head is on the right of the picture, which puts his right side toward the top of
the picture. The shirt sponsor text reads top to bottom, which confirms that. The lower leg has the white tape below the knee
that he wears on his left leg.

## How pictures were chosen

Frames were chosen across every usable shot and every phase of the kick, plus the celebration run for ordinary upright poses.
Frames are at least 3 apart, more in slow motion, so that near-duplicates are left out. A frame was skipped if he was under
about 100 px tall, too blurred to place joints, or mostly hidden behind other players. That is why there are 61 pictures and not
the 100 aimed for.

Each crop imitates a player detector. The box around his joints is padded about 25% and given a small random shift and scale,
seeded by the frame number so that it can be repeated. The crops are at native resolution, saved as JPEG quality 92.

## How joints are defined

The joints, in this order: head (centre of the head), neck (base of the neck, between the shoulders), then left and right
shoulder, elbow, wrist, hip, knee, ankle, and toe (tip of the boot).

**Left and right are his own sides, not the sides of the picture.** When his chest faces the camera, his right is on the left of
the picture. When his back faces the camera, his left is on the left of the picture. When he is upside down or lying down, his
sides were worked out from how his body is turned. The tape on his left leg and the number on his back helped. Each limb keeps
the same identity through a shot.

Visibility: **2** clearly seen, **1** hidden but its position can be inferred, **0** cannot be placed (x = y = 0).
The joint counts are 817 at 2, 158 at 1 and 1 at 0. The bounding box is the labelled joints padded 15%.

## How it was made

An AI agent (Claude) placed every mark by eye, looking at enlarged views of each crop. No pose model was used. Each joint has the
agent's own estimate of its accuracy in px, in `marks_by_eye.json`. `marks_frame.json` holds the same marks in full-frame
coordinates. `build.py` rebuilds the crops, the COCO file, the check sheets and the checks from that file.

`checks/check_*.jpg` draw the labels on every picture: his left in red, his right in blue. All three sheets were looked at and
fixes were made. `checks.json` holds two automatic checks:
- Hips against shoulders: no frame has the hips pointing the opposite way to the shoulders.
- Facing flips and limb length jumps between neighbouring frames of a shot: 10 facing flips (mostly real turns and rolls) and 40
  limb length jumps above 1.6x (mostly foreshortening, and arms placed at visibility 1).

### A second, independent marking by a vision model (prepared, not run)

`mark_model.py` asks a vision model through the OpenRouter helper to mark the same 16 joints. Its prompt defines the joints and
his own left and right. It does not include any of the marks above.

```
uv run -q python training/dataset/ronaldo_test/mark_model.py plan    # what it would cost, no key needed
uv run -q python training/dataset/ronaldo_test/mark_model.py run     # default google/gemini-4-argon, cap $2.00
```

Options: `--model`, `--cap`, `--est`. It reads the key once per run, keeps it only in memory, and never prints or saves it. It
stops before a call would pass the cap. It saves each raw answer in `model_marks/raw/`, and a rerun skips the pictures already
done. The expected cost is about $1.22 (61 calls at about $0.02 each), plus retries.

`rehearse_model.py` proves all of this with a fake key and a fake model, and never touches the network.

`compare.py` then measures the distance between each mark and the model's mark, in px and as a percentage of his height. A joint
"agrees" if the two marks are within 4% of his height and on the same side. It writes `compare/agreed.coco.json` (agreed joints
only), `compare/disagreements.json`, and `compare/review10.jpg` (the 5 pictures with the most disagreement plus 5 at random; the
agent's marks are filled dots, the model's are rings, and a yellow line joins each pair that disagrees).

## What is weak

- The labels are one agent's judgement, by eye. They have not been checked by a person or a second marker yet.
- The low and pitch shots are partly hidden and blurred. Their joints are the least certain.
- Which side is which is uncertain in parts of the live and low shots. In frame live 414 it is not clear whether we see his front
  or his back.
- In the celebration run the legs cross, and their sides were decided mostly from where the hips are.
- Many arm joints are at visibility 1, because the arms are hidden behind the body.
- The live shot is small: his height is under 130 px there. Frame live 446 is about 100 px.
- There are 61 pictures, not about 100. The side close-up and the celebration run make up most of the set.
