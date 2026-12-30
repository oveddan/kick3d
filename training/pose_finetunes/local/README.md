# Why does fine-tuning make the pose model worse? Local test

## Verdict
- **Loading does not lose the pose knowledge.** Loaded into our 20-joint model, the stock weights score the same as stock before any training.
- **The local fine-tune ended far closer to stock than hosted v2, but did not beat stock** (error 7.7, stock 6.7, hosted v2 15.7).
- So the recipe alone does not explain hosted v2 here. **Most likely, the hosted runs did not start from the stock pose weights.** This is not proven.
- No recipe that beats stock was found. The gentler-rate variants (E3) were **not run**: training was stopped on request.

Errors are medians in % of the player's height. Reach is how far wrists and ankles sit from the hips; 1 is right, lower means bunched up.
"Unseen angle" is 31 front pictures scored against our fitted labels (324 joints, 14 ankles, 76 reach points).

## E0: the start (done, no training)
| Model, unseen angle | joint error | ankle error | reach |
|---|---|---|---|
| Stock, hosted answers | 6.6 | 7.0 | 0.97 |
| Stock, run here | 6.7 | 7.6 | 0.98 |
| **20-joint model, just loaded, no training** | **6.9** | **8.8** | **0.97** |
| Hosted v1 | 12.5 | 22.7 | 0.69 |
| Hosted v2 | 15.7 | 19.8 | 0.69 |

- No weight is missing from the checkpoint, and nothing is set to random numbers. 675 of 736 tensors are identical.
- Changed on purpose: per-joint tables grow from 17 to 20 rows, class rows move, and the uncertainty outputs are set to zero.
- The new rows are copies: neck starts as nose, left toe as left eye, right toe as right eye.
- **Joint order matters.** Rows are matched by position, not name. v1's 16-joint order gives joints the wrong start: error 36.4, reach 0.52 before training.

## E1: can it learn 20 pictures? (done, 60 epochs, 300 steps, same 20 pictures)
- Yes: error 7.3 to 1.4, ankles 10.8 to 1.9. It got worse first (17.1 at step 100) and passed stock level at about step 150.
- Early on the keypoint loss fell while positions did not improve: the model was becoming more certain, not more right.
- **Toes were not learned** (error 53). They stayed on the eyes they were copied from (0.2% apart).

## E2: the v2 recipe, 203 pictures, from stock weights (done, 24 epochs, not the hosted 50)
| Epoch | unseen: error | ankle | reach | own training pictures: error (41 sampled) |
|---|---|---|---|---|
| 0 | 6.9 | 8.8 | 0.97 | 6.3 |
| 1 | 9.5 | 21.9 | 0.87 | 7.0 |
| 3 | 16.0 | 21.7 | 0.52 | 8.5 |
| 6 | 9.6 | 11.0 | 0.82 | 2.6 |
| 14 | 6.9 | 7.7 | 0.90 | 1.4 |
| 24 (also the package's chosen best) | 7.7 | 9.0 | 0.83 | 1.0 |

- The unseen angle is damaged from epoch 1, then mostly recovers. It never beats the start on joint error. Training pictures keep improving.
- Toes stay wrong (48 on the unseen angle; 53 on training pictures).
- Hand marks, read once at the end (24 ankles): stock 4.0, this model 13.9, v1 24.5, v2 29.6. Still clearly worse than stock.

## Did the hosted runs start from stock? Clues, not proof
- Five earlier hosted runs of this model type could not find the player for at least their first 12 epochs (box score 0; one never did properly). From stock weights here: 97 after one.
- Hosted v2's toes are not stuck on the eyes (30 to 50% away). In both local runs from stock they are.
- Against: a local random start (**partial**, stopped at 3 of 6 epochs; picture backbone kept) scored 32 to 54, so it does not match the hosted curves either.

## For the next hosted run
- Ask the RF-DETR team: does a hosted keypoint fine-tune load the stock pose weights, and how can we see it in the log?
- Check: the box score should be high after epoch 1. If it is 0, stop the run.
- Keep the stock 17 joints first, in stock order. Ask how added joints should start; toes copied from eyes did not move here.
- Lower learning rate, or a non-zero direct position loss (hosted weight is 0), are ideas only. Neither was tested.

## Limits
- One unseen angle, one clip, 14 ankles, one run per setting. A 2-epoch run of the same recipe gave 16.5 at epoch 1, not 9.5, so early epochs vary a lot.
- Settings are from an earlier hosted run; v2's own were not recorded. Batch size 4 is the package default, a guess.
- Apple GPU, about 1.55 s per step, E2 36 minutes. GPU and CPU gave the same losses and gradients on one batch.
- rfdetr 1.13.2; the stock checkpoint was already on this machine (its md5 matches the package's).

## Files
`e0_start.py`, `train.py`, `check_device.py`, `twins.py`, `hosted_twins.py`, `report.py`: one command each, at the top of the file. `results.json`, `curves.jpg`.

**Correction, 2026-12-23 (later):** the hosted `map50` / `map5095` numbers this file calls "box scores" are keypoint (OKS) scores, per the API reference and a rescoring of v1's boxes (100 / 88). Any line above that reads a hosted score of 0 as "could not find the player", or advises stopping a run on a box score of 0, misreads a keypoint score. See `training/pose_finetunes/v3/epochs_v1.json`, `epochs_v2.json`.
