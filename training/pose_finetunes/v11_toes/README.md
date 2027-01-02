# Pose round 11: toes in a 17-joint skeleton

A hosted `rfdetr-keypoint-two-stage` training fails at export with our 20-joint skeleton and finishes with COCO's 17 names. So the toes are put into two of COCO's slots, in two ways (`slots.py`):

- **A**: toes where COCO has the ankles. No ankles, so it cannot feed the 3D chain. It is a comparison of where the toe slot starts.
- **B**: ankles kept, toes where COCO has the ears.

**The toe is the tip of the boot**, in the labels, in the marks and in every score.

## Result

**Both ways work.** All four trainings passed export, and the repurposed slots moved to the feet. In the median, toes on Pulisic's front view miss by 3.3 to 4.5% of his height, where v9 missed by 10.3%. **ViTPose is still more accurate**: 3.2%, and 9.5% of its toes miss by more than 10%, against 19 to 24% of ours.

Median / 90th percentile / share over 10%, in percent of the player's height:

| Model | Toes, front view (21 marks) | Ankles, front view (24) | Swaps | Toes, 36 pictures (60) | Ankles, 36 pictures (69) | Swaps |
|---|---|---|---|---|---|---|
| ViTPose | 3.2 / 9.7 / 9.5% | 1.6 / 4.3 / 4.2% | 3 of 31 | 2.8 / 17.2 / 15.0% | 1.4 / 13.4 / 11.6% | 3 of 33 |
| v9 | 10.3 / 27.4 / 52.4% | 4.0 / 35.5 / 33.3% | 3 of 31 | not stored | not stored | |
| c, no toes | none | 2.0 / 6.4 / 8.3% | 0 of 31 | none | 1.8 / 12.5 / 11.6% | 3 of 33 |
| A | 3.5 / 15.9 / 19.0% | none | 0 of 31 | 3.5 / 37.1 / 25.0% | none | cannot be seen |
| B | 4.0 / 14.7 / 23.8% | 1.6 / 6.2 / 8.3% | 0 of 31 | 3.1 / 23.9 / 20.0% | 1.8 / 10.8 / 11.6% | 3 of 33 |
| B3 | 4.5 / 12.3 / 19.0% | 2.0 / 11.3 / 16.7% | 1 of 31 | 3.9 / 15.3 / 16.7% | 2.0 / 13.0 / 13.0% | 3 of 33 |
| B3 again | 3.3 / 15.6 / 23.8% | 1.6 / 9.1 / 12.5% | 1 of 31 | 3.7 / 34.3 / 21.7% | 2.0 / 35.0 / 15.9% | 3 of 33 |

The two sets of marks are not independent: 12 of the 36 pictures are the front view, so its 21 toe and 24 ankle marks are in both columns. A swap is a picture whose left and right joints fit clearly better exchanged. Toes are not counted, and it is given out of the pictures in which it could be seen: A has no ankles, and the 36 pictures have only feet marked.

- **Where the toe slot starts makes no difference we can measure.** A and B are level on toes. B keeps the ankles, so B is the one to use.
- **More pictures and better labels (B3) show no gain on a person's marks.** Two runs of the same training differ as much as B and B3 do, so these tests cannot rank the recipes.
- **On the 25 Ronaldo pictures the order is the other way round**: ViTPose's toes miss by 12.8%, ours by 6.4 to 7.7%. An AI placed those marks by eye and every model is poor there (37 to 51% over 10%), so we do not build on it.
- **On Lamine Yamal's clip, never trained on, B3 has fewer big misses in both runs**: toes 6.2 and 5.2% at the 90th percentile, B 33.3%. That is against ViTPose, not a person. Between cameras, Everton points the same way and Modrić is level.
- **A new kind of error in B3**: in a few pictures a toe sits on the other foot than its ankle.
- **An AI looked at 100 boots** of the held-out clips, 25 for each model, blind (`judge.py`). On the tip or near it: ViTPose 18, A 20, B 22, B3 23 of 25. Too few to rank, and it can be wrong. 70 of the 100 are "near"; only 13 are on the tip.

| | Model id | Training | Ran, January 1, 2027 |
|---|---|---|---|
| A | `3d-sports/kick-pose-v11-toes-a-1-rfdetr-keypoint-two-stage-t1` | `211e73bc58e4e6137f31` | 14:49 to 15:20 |
| B | `3d-sports/kick-pose-v11-toes-b-1-rfdetr-keypoint-two-stage-t1` | `5379321e7fb494c434f3` | 14:49 to 15:05 |
| B3 | `3d-sports/kick-pose-v11-toes-b3-1-rfdetr-keypoint-two-stage-t1` | `8e350695b985773e87fa` | 15:11 to 15:40 |
| B3 again | the same, `-t2` | `59b432c8340bc658d1c7` | 15:43 to 16:08 |

## Scoring, fixed before the first training

`held_out.json` lists the pictures and `score.py` measures. Both were committed before a training was started. The list has not changed. In the script one thing did, in review: swaps are given out of the pictures in which one could be seen, not out of all. Full table: [`score_table.md`](score_table.md).

- **Never trained on**: Everton, Modrić and Lamine Yamal (whole clips), Pulisic's front view, the 36 Pulisic pictures that a person marked, the 25 Ronaldo test pictures. 24 of the 36 are views that c, A, B and B3 saw at other frames. `build_sets.py` stops if one of these pictures is about to be written into a training or validation set.
- **Other clips in the camera table are in training**, and B3 was trained on the very frames of 63 of those 217 pictures (c, A and B on 14). Those rows are no test, and least of all for B3.
- **Camera rows are consistency, not truth**: each toe is compared with where the toes in the other cameras put it. Coverage is how many could be measured.
- Lamine Yamal's 44 pictures are compared with ViTPose, so ViTPose cannot lose there.

## Data

Trainings A and B have version c's pictures (253 train, 40 validation, 2 test) and the same toe labels: a person's correction where there is one, else ViTPose's if it passes `toe_rule.py`.

B3 adds new pictures and better feet, in B's slots: 715 train, 60 validation, 2 test.

- **Feet that several cameras agree on** (`consensus.py`). Where two or more solved cameras see the player at the same instant, ViTPose's raw toes and ankles are triangulated, smoothed over 5 instants and drawn back. Cameras must agree within 5% of his height; that limit was set once, before any check. Where they disagree, the joint has no label. One camera only: ViTPose's own point, if it passes the rule.
- **Near contact** every usable frame within 0.25 s is taken. Elsewhere near-duplicates are dropped and pictures are chosen to spread over pose and view, both by distance in the pose and view embedding of `experiments/embeddings`, at most 20 per clip and 30 per kit.
- Validation is by whole shot.

New pictures in B3, by clip:

| Clip | Candidates | Rejected by the filter | Near-duplicates | Taken near contact | Taken for pose and view | Validation |
|---|---|---|---|---|---|---|
| Salah | 443 | 179 | 119 | 86 | 20 | 5 |
| Ipswich–Chelsea | 397 | 156 | 172 | 15 | 20 | 0 |
| Ipswich–Chelsea, second clip | 190 | 12 | 124 | 15 | 9 | 12 |
| Milan–Como | 165 | 84 | 37 | 27 | 15 | 0 |
| Milan–Frosinone | 95 | 4 | 46 | 25 | 11 | 0 |
| Brazil | 287 | 116 | 102 | 25 | 20 | 0 |
| Bellingham | 58 | 25 | 5 | 26 | 1 | 0 |
| De Bruyne | 24 | 17 | 0 | 6 | 1 | 0 |
| Serie A | 23 | 6 | 1 | 14 | 1 | 0 |
| Ronaldo | 21 | 21 | 0 | 0 | 0 | 0 |

Private clips: 128 pictures.

Pulisic's clip gives no new pictures, because most scoring pictures come from it. In the clips of earlier rounds, frames near a marked scoring picture were never candidates. Frames of the camera table were.

Is the cameras' word better than ViTPose's? On Pulisic's hand-marked frames (never in training), median / 90th percentile / share over 10%:

| | n | ViTPose in that picture | the cameras' consensus |
|---|---|---|---|
| Toes | 40 | 3.1 / 32.2 / 15.0% | 3.4 / 10.0 / 10.0% |
| Ankles | 49 | 1.6 / 45.3 / 16.3% | 1.8 / 5.2 / 8.2% |

It removes most of the big misses and costs a little in the middle. Three more marked toes are not in the table, because the cameras disagreed there and gave no label. `label_check.py` prints these numbers; they need the local data.

## What the platform does with the slots

- **Flip pairs**: no augmentation is set, and the recipe that Roboflow's API returns for both model types names no flip, mirror or symmetry. So no left slot is exchanged with a right one.
- **Tolerance per joint**: not shown for the keypoint head. The open-source `rfdetr` package judges with COCO's tolerances (ear 0.035, ankle 0.089). If the hosted trainer does too, a toe in an ear slot is judged more strictly than one in an ankle slot. We cannot see this.
- In every finished two-stage training all 17 joints had labels, so A keeps its ears labeled.

## Workflows

Definitions were sent with the request; nothing was saved on Roboflow.

| Step | Where it ran | Why | What Roboflow would need to change |
|---|---|---|---|
| Player crops and CLIP embeddings, for the balance of kits | Workflow: Python block, `dynamic_crop@v1`, `clip@v1` (`kit_groups.py`) | The blocks exist and work. Public clips only | Our block had to give `image_dimensions`, or the engine answers 500 with a `NoneType` error. A clear message would do |
| Labels by ViTPose | Local service | No ViTPose block | A ViTPose block, or any pose model with toes |
| Consensus of cameras, near-duplicates by pose | Local scripts | Needs several videos and solved cameras at once | A step over a whole set of pictures, not one batch |
| Upload with labels | Test on 3 pictures: `roboflow_dataset_upload@v2` (`upload_block_test.py`). Real upload: SDK, one zip | The block said all 3 were registered, but they wait for a person's approval and are in no split. They went to project A with B's slots by mistake, so they must not be approved there. Its limits start at 10 pictures a minute | A split setting, a way past the approval queue, and the joint order of the project |
| Version, training | API | No block | A training block |
| Toe judge | Workflow: `google_gemini@v8` (`judge.py`) | Works | Nothing |

## The 20-joint export failure, for a bug report

**Title**: two-stage keypoint training with 20 joints trains to the end and fails at ONNX verification.

- **Where**: `rfdetr-keypoint-two-stage`, stage `keypointHead`, after its last epoch. The detector stage finishes.
- **Set**: `kick-pose-v2` version 1 (that project has since been removed), 203 train, 21 validation, 22 test, one class, 20 joints: COCO's 17, then neck, left_toe, right_toe.

| Training | Stage | Head | Epochs | Error |
|---|---|---|---|---|
| `320c17520967c8ff6ecb` | `0d05e3dc787e02b9c918` | rfpose-large | 38 | `Stage "keypointHead": ONNX verification failed for sigmas: max abs difference 0.0107421875 > 0.001` |
| `c19a8a6624fb82a84042` | `2354f9cab1bd9c5eb783` | rfpose-large | 44 | the same, `0.004302978515625 > 0.001` |
| `7a94e8bd5dc24ede4225` | `00cd0d6171d64fb2801c` | rfpose-medium | 36 | the same, `1.75 > 0.001` |

- **Control**: `97776fe8e69d95f7384f`, the same 203 training pictures with only COCO's 17 joints, finished. So did every 17-joint two-stage training since, these included.
- **Also fine**: one-stage `rfdetr-keypoint-preview` exports with 15, 19 and 20 joints.
- **Not known**: why. A two-stage training with 18 or 19 joints was never tried.

## Limits

- The labels are ViTPose's own positions, except where a person placed them or several cameras moved them. Apart from those, a model can at best match ViTPose.
- A and B also differ in where the toe slots start: an ankle slot begins next to the toe, an ear slot far from it.
- The test is small: 21 toe marks and 24 ankle marks on the front view, all from one clip. One toe mark moves the share over 10% by 5 points.
- v9 could not be asked again, because its project is gone. Its rows are answers stored on December 24.

## Not done

- Single-view crops from many more matches, for variety. Needs clips.
- A native 19-joint model, once export works.
- Toe marks checked by a person.

## Run it

```bash
export KICK3D_DATA=<checkout with the videos> KICK3D_KEYHELPER=http://127.0.0.1:8799
python scored_pictures.py && python score.py vitpose    # the scoring set and ViTPose's answers
python build_sets.py existing                           # A and B
python follow.py && python contact_window.py && python consensus.py && python kit_groups.py
python build_sets.py new b                              # B3
python roboflow_round.py b3 upload                      # then generate, verify, train, watch
python ask_models.py && python score.py table
```
