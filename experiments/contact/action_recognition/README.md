# Roboflow's Action Recognition block on our clips

Tried on 2026-12-28.

**Verdict: the block exists on the hosted service, but it has nothing to say about our clips until we train a model.** It runs only models trained on labelled video. The one untrained model is refused by the block, on a picture and on a video. So there are no kick ranges to score. No hosted route gives an embedding of a stretch of video either.

## What it is

Line numbers are of the installed packages: `inference` 1.10.2, `inference_models` 0.44.0, `roboflow_workflows` 0.7.0.

| | |
| --- | --- |
| Names | `roboflow_core/roboflow_action_recognition_model@v1` and `@v2` |
| Inputs | video frames, a model id, optional: class filter, confidence, seconds between calls (stride); v2 also background running for live streams |
| Output | a growing list of `{first frame, last frame, class, confidence}`, and an error text; v2 bundles them with which frames were looked at |
| Models | V-JEPA 2.1 (scores every range) and Cosmos 3 Edge (no scores), both **fine-tuned only**: "This block serves fine-tuned models only" (`action_recognition/v2.py:125`) |
| A text list of actions | no. The class filter only picks among the classes a model was trained on |
| Window and rate | fixed by the model's training, 16 s at 4 samples a second by default (`inference_models/models/base/action_recognition.py:89`). Only the stride is a setting of the block |
| Where it runs | on a video stream or a video file session. A single picture gives an empty list. On one's own machine it needs a CUDA GPU |
| `remote.py` | keeps the frames in the block, and sends each window as a small mp4 to `POST /infer/action_recognition` |
| Visualisation block | `action_recognition_visualization@v1`: a strip along the bottom with a lane for each class, a bar for each range, hatching where nothing was analysed, and a badge with the latest action |

The untrained model, `nvidia/cosmos-3-edge-action-recognition`, reads a whole clip and lists events **in its own words**; it ignores a list of classes. It is served by `POST /infer/action_recognition`, not by the block.

All the files carry the package's install date, so they do not show whether the block is new. Roboflow's documentation calls V-JEPA 2.1 a beta for paid plans.

## What was tried

1. The hosted service's list of blocks (`GET /workflows/blocks/describe`) has 296 blocks, among them both versions and the visualisation block.
2. `try_block.py` sent `action_recognition.json` with the untrained model:

| Way | What came back |
| --- | --- |
| one picture, `POST /workflows/run` | HTTP 500: "Model nvidia/cosmos-3-edge has task type 'vlm', not 'action-recognition', so it has no action recognition contract" |
| the whole De Bruyne clip, video session | all 1355 frames: "was trained on whole videos, so it cannot run on a stream. Send whole clips to the action recognition endpoint instead, or train the model with sliding windows" |

The second is the stated rule of the block (`v2.py:402`) and depends on the model, not on the video, so the other six clips were not sent.

3. **Not tried:** `POST serverless.roboflow.com/infer/action_recognition`, the only route for the untrained model. It is not on the key helper's list, and footage was to go only through Workflows and video sessions. It was not called.

Hosted calls: 4 (the list of blocks, one Workflow run, one video session and its relay addresses). One more was refused by the key helper and never left this machine: the list of blocks asked for at the helper's `/forward` address. It is allowed at its `/sdk/` address, which `experiments/contact/evals/contact/eval_models.py` uses.

## Per clip

What the block would have been scored against, and what the project gets today (stored run `run5`).

| Clip | Block's answer | Shots | Picked as kick shots today | Hand-checked contacts inside a picked shot | Contact within 2 frames today |
| --- | --- | --- | --- | --- | --- |
| Lamine Yamal | not sent | 15 | 10 | 10 of 10 | 8 of 10 |
| Pulisic | not sent | 14 | 6 | 6 of 6 | 4 of 6 |
| Ronaldo | not sent | 14 | 8 | 6 of 6 | 6 of 6 |
| Serie A | not sent | 16 | 13 | 13 of 13 | 9 of 13 |
| Bellingham | not sent | 13 | 11 | no hand check | - |
| De Bruyne | refused on every frame | 11 | 9 | no hand check | - |
| Vinícius | not sent | 11 | 8 | no hand check | - |

The picking step has missed none of the 35 hand-checked kicks. A precision and recall against `experiments/embeddings/failures/out/shots.json` would mean little: its `is_kick_shot` **is** the picking step's own answer, so that step scores 100% there by definition. Scoring another picker needs labels made by a person for all 94 shots.

## Would it fit?

**Picking the kick shots:** possible with a trained model, but there is little to gain: today's step misses none of the known kicks. The default window of 16 s is also longer than nearly all our kick shots, so it would cover several shots at once. The block does not know about cuts.

**Rough contact:** possible with a trained model.

**Exact contact (within 2 frames): not at 4 samples a second.** Samples are then 6 frames apart at 25 frames a second and 15 at 60. The rate can be raised in training. From the V-JEPA code (`vjepa2_1/model.py:38-66`):

- a window has an even number of frames, 2 to 256, and at most 81,920 tokens; 256 frames at the default 384 x 384 pixels still fit;
- 64 frames at 25 a second cover 2.6 s, and 256 cover 10.2 s;
- the documentation says the rate cannot exceed the slowest video's: 25 a second for us (Ronaldo, De Bruyne). One sample is then 1 frame of those clips and 2.4 frames of a 60 a second clip.

So 64 frames at 25 a second, with a short class such as "contact" and overlapping windows, is worth asking for. Whether its range edges are right to 2 frames is unknown.

**Training:** an Action Recognition project; videos with time ranges marked by hand, in a train and a valid split; training on the platform. Roboflow suggests a few dozen clips and reports 8 h (V-JEPA) and 12 h (Cosmos) for 2 hours of video, at 2 credits a GPU hour. We have 35 checked kicks from **four goals**, which is too few different goals to train on and still test fairly. No way to upload one's own weights for it was found.

## An embedding of a stretch of video?

**No hosted route gives one.** Of the 296 hosted blocks, three make embeddings, each from one picture:

| Block | Takes |
| --- | --- |
| `clip@v1` | a picture or a text |
| `perception_encoder@v1` | a picture or a text. The model behind it accepts a list of pictures, but gives each its own embedding |
| `embedding_model@v1` | a picture, for a ResNet, ConvNeXt, ViT or DINOv3 classifier |

The action recognition block and its route return ranges only.

V-JEPA does compute what we would want. `vjepa2_1/model.py:509` is `logits, intervals = self._model.head(self._model.encoder(inputs))`: the encoder's output describes the window in steps of 2 samples and 16 x 16 pixels, and is thrown away after the head. The platform would have to return it, averaged over the picture for each time step, as an embedding, and offer the base encoder without a fine-tune.

So the two numbers of `experiments/embeddings/video/` (pairs lined up within 2 frames, and telling the same kick from other clips) could not be measured for a video model. At 4 samples a second only the second could be: the steps would be half a second apart. To slide a shot to within 2 frames, a 25 a second clip needs about 25 samples a second, and a 60 a second clip more.

## Run it

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B experiments/contact/action_recognition/try_block.py picture debruyne
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B experiments/contact/action_recognition/try_block.py video debruyne

The answers are kept in `out/`, not in git; a second run makes no calls. With a trained model, change `UNTRAINED_MODEL` in the script.

## Sources outside the code

- [Train, Evaluate, and Deploy Action Recognition Models](https://roboflow.com/blog/action-recognition): training hours, credits, a few dozen clips
- [V-JEPA 2.1](https://docs.roboflow.com/models/supported-models/v-jepa-2-1): beta, the rate and window settings
- [Fine-Tune NVIDIA Cosmos 3 Edge](https://roboflow.com/blog/fine-tune-cosmos-3-edge): its training settings
