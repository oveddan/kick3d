# Workflow Evals of the contact frame

**State, 2026-12-28 23:23: both evals have run on all 48 cases.** On the 35 kicks with strong labels, Gemini Argon is within 2 frames on 24 and 25 (two runs), Gemini Decision 2 on 19, GPT-6 Luna on 8.

Contact frame within 2 frames of the hand label. In brackets the stored run from before the evals; GPT-6 Luna has none.

`contact`, run `b700b74d-c615-4d18-b1d9-ce2bd108fe65`:

| clip | Gemini Argon |
|---|---|
| Serie A | 6/13 (8) |
| Lamine Yamal | 8/10 (9) |
| Pulisic | 5/6 (6) |
| Ronaldo | 5/6 (6) |
| **strong labels** | **24/35 (29)** |
| Bellingham (weak labels) | 4/10 (3) |
| Vinícius (weak labels) | 0/3 (1) |
| **all** | **28/48 (33)** |
| crashed, counted as wrong | 1 |
| middle time a case | 26 s |

`compare`, run `eef98ab3-8551-4983-964d-6a190e98392b`:

| clip | Gemini Argon | Gemini Decision 2 | GPT-6 Luna |
|---|---|---|---|
| Serie A | 7/13 (8) | 4/13 (3) | 4/13 |
| Lamine Yamal | 8/10 (9) | 5/10 (5) | 3/10 |
| Pulisic | 5/6 (6) | 5/6 (4) | 0/6 |
| Ronaldo | 5/6 (6) | 5/6 (5) | 1/6 |
| **strong labels** | **25/35 (29)** | **19/35 (17)** | **8/35** |
| Bellingham (weak labels) | 4/10 (3) | 3/10 (2) | 0/10 |
| Vinícius (weak labels) | 1/3 (1) | 0/3 (1) | 0/3 |
| **all** | **30/48 (33)** | **22/48 (20)** | **8/48** |
| crashed, counted as wrong | 1 | 3 | 3 |
| middle time a case | 29 s | 14 s | 13 s |

How to read them:

- **Crashes count as wrong.** 13 of the 304 case runs on the evening of 2026-12-28 (28 and 48 cases, both evals) died on Roboflow's custom Python server, each time another case.
- **It compares two set-ups, not only models.** Argon gets sheets of the whole film. The other two get strips, cropped with the kicker box Argon had found.
- **The labels of Bellingham and Vinícius are weak**, so read their rows with care.
- **Argon's answer can hang on invisible changes to the pictures.** ronaldo_0, seriea_7 and yamal_9 were right in the stored run and wrong in every eval run; seriea_11 gave no frame in both 48-case runs. The frames, their order, the questions and the model settings are the same. But the eval's two extra blocks (TakeFilm, CutFilm) make the service save every frame as JPEG again on the way. Without them ronaldo_0 is right 3 times of 3; the other three stay unsteady. The chain's own Workflow does the same when only the JPEG quality of its frames is changed: over the four cases 12 of 24 runs were right. Asked again three times for all 35 strong kicks (`experiments/contact/steady_contact/`), the chain is right in 84 of 105 runs with its own pictures, which is 28 of 35 a run, and in 76 of 105 when the same frames are saved at a slightly lower JPEG quality.

| eval | Workflows | checks |
|---|---|---|
| `contact`: "kick3d contact frame" | the live chain's exact-contact step (3 Gemini Argon calls a case) | contact within 2 frames of the hand label; within 60 s |
| `compare`: "kick3d contact Argon against decision models" | that step, and the strips step with `decision_model@v1` as `gemini-decision-2` and as `gpt-6-luna` | the same two |

- The two decision variants ask the same yes/no question, word for word, once a strip (5 frames): 34 to 83 strips a case, 3,219 calls a variant for all 48 cases.
- Those are all the models `decision_model@v1` offers (read from the hosted list). `open_ai_decisions@v1` offers only GPT-6 Luna, so it is left out.
- Argon is asked differently: sheets of numbered frames, free text. And the strips were cropped with the kicker box Argon had found, so the decision variants are not independent of it.

## Cases

48 hand-labelled contacts: Serie A 13, Lamine Yamal 10, Bellingham 10, Pulisic 6, Ronaldo 6, Vinícius 3. 35 labels are strong, 13 weak (Bellingham, Vinícius). De Bruyne has no labels.
Truth is a video frame number, as is the Workflow's `contact_frame` (-1 when it gave none, which fails the check). Because of the -1, read the pass rate and not the average error.
An eval input is one picture, so a shot's frames travel as tiles of 4 JPEGs (the strips: 2) that the first blocks cut up again. `contact/cases/cases.json` is in git, the pictures (827 MB) are not: `build_cases.py` makes them again.
The table shows the stored runs on the same pictures in brackets: Argon 29 of 35 strong, Gemini Decision 2 17 of 35.

## Run

The key helper must have been started after the change of 2026-12-28.

```sh
export KICK3D_KEYHELPER=http://127.0.0.1:8799
P="pipeline/workflow/.venv/bin/python -B experiments/contact/evals/contact/run_eval.py"      # in zsh: ${=P}
${=P} contact --dry-run --limit 3        # prints the requests, sends nothing
${=P} --list-decision-models             # reads the hosted list of decision models
${=P} contact --check                    # reads the schemas and has the checks judged; creates nothing
${=P} contact --limit 3                  # the first real run
${=P} compare
```

A new decision model is one line in `DECISIONS` (`contact/build.py`) and one in `WORKFLOWS` (`contact/run_eval.py`). The helper allows at most 6 Workflows and 48 cases a run. `--run ID` reads a run that was started before.
Results go to `contact/out/<eval>/<time>/`: `table.md`, `results.json` and every answer as it came.

## Limits found

- **A picture may have 40 million pixels.** 39.6 was taken; 40.3 got "Uploaded bytes are not a valid image".
- **Eval calls are limited twice**: about 50 in 5 minutes, and a long limit. On 2026-12-28 the long one came after some 450 calls in 46 minutes and asked for a wait of 10.7 hours, which ended 12 hours after the first call. That evening 343 calls in 80 minutes did not reach it.
- **Uploads are what costs calls**: 13 a case (6 pictures of 2 calls, and the case), once. A run on cases that are there takes about 10 to 25.
- `run_eval.py` starts calls at least 8 s apart (at most 38 in 5 minutes) and looks at a run every 2 minutes. It waits out the short limit and stops at the long one, naming the time. The same command goes on from there.

## On Roboflow after a run

In the workspace `3d-sports`: one Eval Dataset ("kick3d contact frames") with the cases and their pictures, one set of checks and one Eval an eval, and a Run each time. No project shows up in the answers.
Now there: the dataset with all 48 cases, both evals, 4 runs of `contact` (the first failed, a wiring mistake of ours) and 3 of `compare`. Also some pictures without a case, from the size test and broken-off uploads.
A second run uses them again by name. Workflows are sent inline, not saved.

**Evals, Runs and Cases can be deleted in the app. By Roboflow's docs the checks (Specs) and Eval Datasets cannot**, so an emptied dataset stays. The helper refuses every delete.
