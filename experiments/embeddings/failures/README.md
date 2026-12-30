# Do the shots where the camera is refused look alike?

An experiment, outside the product path. One frame a shot is turned into an embedding (a list of numbers that is similar for pictures that look similar) by a model hosted on Roboflow, then clustered, then used to guess the camera step's verdict.

**Answer: partly.** Refused shots tend to be close-ups, blurred pans and low or behind-the-goal views. With CLIP and a linear classifier the verdict is guessed for 46 of 58 shots (79%), against 31 (53%) for always saying "solved". It is not good enough to skip shots: it would also drop 4 or 5 of the 31 shots whose camera is solved.

## Run it

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B experiments/embeddings/failures/embed_shots.py clip
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B experiments/embeddings/failures/embed_shots.py perception_encoder
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/failures/analyse.py clip perception_encoder

`out/` holds the footage, the embeddings and a contact sheet of each cluster, and is not in git. `scatter.png` has no footage; the project's `.gitignore` leaves out every png, so it is not in git either.

## Method

- **Labels**: the stored run `run5`, all seven clips. The camera is only tried on a kick shot with a contact frame. The run also stores "refused" for 7 kick shots without one; here they are "not tried" and are left out of the camera question.
- **Frames**: the middle frame of all 94 shots and the contact frame of the 58 shots that have one, 640 pixels wide.
- **Models**, each a one-step Workflow sent inline, 8 pictures a request, 19 requests a model: `clip.json` (`roboflow_core/clip@v1`, ViT-B-32, 512 numbers) and `perception_encoder.json` (`roboflow_core/perception_encoder@v1`, PE-Core-L14-336, 1024 numbers).
- **Guesses**: the 5 most similar shots vote, or a linear classifier (ridge regression). A shot is always guessed from the other six clips only.
- **Chance**: the same scoring with the labels shuffled within each clip, 1000 times.

## Shots

| Clip | shots | kick shots | camera solved | refused | not tried (no contact) |
|---|---|---|---|---|---|
| yamal | 15 | 10 | 5 | 4 | 1 |
| pulisic | 14 | 6 | 3 | 2 | 1 |
| ronaldo | 14 | 8 | 6 | 1 | 1 |
| seriea | 16 | 13 | 6 | 7 | 0 |
| bellingham | 13 | 11 | 6 | 5 | 0 |
| debruyne | 11 | 9 | 4 | 2 | 3 |
| vinicius | 11 | 8 | 1 | 6 | 1 |
| all | 94 | 65 | 31 | 27 | 7 |

## Is the camera refused? Shots guessed right, linear classifier

| Clip left out | shots | always "solved" | CLIP, middle | CLIP, contact | Perception Encoder, middle | Perception Encoder, contact |
|---|---|---|---|---|---|---|
| yamal | 9 | 5 | 8 | 9 | 8 | 9 |
| pulisic | 5 | 3 | 5 | 4 | 4 | 4 |
| ronaldo | 7 | 6 | 4 | 5 | 6 | 5 |
| seriea | 13 | 6 | 11 | 12 | 9 | 10 |
| bellingham | 11 | 6 | 8 | 8 | 8 | 6 |
| debruyne | 6 | 4 | 5 | 3 | 2 | 5 |
| vinicius | 7 | 1 | 5 | 5 | 4 | 4 |
| **all** | 58 | **31 (53%)** | **46 (79%)** | **46 (79%)** | **41 (71%)** | **43 (74%)** |
| refused shots found, of 27 | | 0 | 19 | 20 | 16 | 15 |
| solved shots called refused, of 31 | | 0 | 4 | 5 | 6 | 3 |

Shuffled labels never did as well in 1000 tries, in any of the four columns.

The vote of the 5 most similar shots, in all: CLIP 36 (62%) from the middle frame and 47 (81%) from the contact frame; Perception Encoder 32 (55%) from either, which shuffled labels often reach (8% and 15% of the tries).

**Is it a kick shot?** From the middle frame of all 94 shots, linear: CLIP 90 (96%), Perception Encoder 91 (97%), against 65 (69%) for always "yes". This repeats the hosted picking step's answer, not a truth checked by a person.

## Clusters (CLIP, middle frames)

| Cluster | what the frames show | shots | solved | refused | not tried | not a kick shot |
|---|---|---|---|---|---|---|
| 1 | the broadcaster's opening and closing graphics | 4 | 0 | 0 | 0 | 4 |
| 2 | crowd, graphics and dark or cropped close-ups off the pitch | 9 | 0 | 0 | 0 | 9 |
| 3 | low, close views of two to four players, hardly any pitch lines | 10 | 0 | 10 | 0 | 0 |
| 4 | celebrations and faces, players filling the frame | 14 | 0 | 0 | 0 | 14 |
| 5 | yellow Brazil shirts: grouped by kit, wide and close views mixed | 14 | 4 | 7 | 1 | 2 |
| 6 | mostly wide views with lines and goal; also blurred pans and views by the goal | 43 | 27 | 10 | 6 | 0 |

Cluster 3 is refused throughout, but 6 of its 10 shots are from one clip (seriea). The other 17 refusals sit among solved shots in clusters 5 and 6. Perception Encoder groups mainly by match: 90% of shots have their most similar shot in the same clip (CLIP: 67%), and none of its clusters is purely refused kick shots.

## Limits

- 58 shots from 7 clips, 65 with the ones not tried: one shot is 1.7 points, and shots of one clip are not independent.
- Ronaldo is guessed worse than by always saying "solved". The shots wrongly called refused are mostly his close replays and De Bruyne's, whose cameras are solved.
- The number of neighbours and the ridge penalty were set by hand before scoring. Tried afterwards, penalties from 0.03 to 3 give 40 to 46 for CLIP's middle frame, so 46 is the top of that range; a penalty of 10 gives 31, no better than always "solved".
- The labels are what our solver did in one run, not whether a camera could be solved. In `run6` two of the 58 verdicts differ (pulisic 0, vinicius 1).
- One frame stands for a whole shot. The solver also tries other frames of it.
- Not compared with simpler signs, such as the length of pitch lines, which the picking step already measures.
