# Where would a yes/no "decision" model help in this video pipeline?

## The pipeline
We rebuild one soccer kick in 3D from a broadcast highlight video (1 to 2 minutes, 1080p, 25 to 60 fps) that shows the same kick live and then in 5 to 12 replays from other camera angles, some in slow motion. Steps:

1. Cut the video into shots. A cheap detector compares small fingerprints of neighbouring frames. On an unseen video it found 14 of 14 transitions with no false alarms. Dissolves are its weak spot on other videos (25 of 29).
2. Pick the shots that show the kick (not celebrations, crowd, graphics). A vision model describes a 6-frame sheet per shot, then one call groups them. 10 of 10 on the unseen video.
3. Find the frame where the foot first meets the ball in each picked shot (needed to within 1 frame at real speed, 2 in slow motion; it lines the replays up in time). A vision model looks at a sheet of 36 frames across the shot, then at 25 consecutive frames cropped on the kicker, and names a frame or says "no contact". When it answers it is usually right (14 of 16 answers on the unseen video), but it gives no answer for 4 of 10 shots, all wide views where the kicker is about 60 to 150 px tall.
4. Solve each shot's camera from the painted pitch lines, then accept or refuse the result by how well the projected pitch model matches the picture. Wide shots can be solved; close-ups with no lines cannot. 4 of 34 frames accepted on the unseen video.
5. Find 2D joints in each picture (a pose model). Known failures: left and right feet exchanged; a confident point placed on a blurred or hidden foot.
6. Combine the angles into 3D.

Known limits: it assumes one kick per video; a replay where the kicking foot is hidden is dropped; a dribble with no single strike is not handled.

## The model we are asking about
A "decision" model: it does not write text. One request holds an input (text, images, audio, video clips, PDFs; several media items can be sent and labelled, for example "Clip A", "Clip B") and up to 1,000 typed questions. Each question is one of: yes/no answered as a probability from 0 to 1; a choice among listed options with a probability for each; a score on ordered levels. It returns no timestamps and no free text. Price is about $0.10 per million input tokens, output free. Video frame rate and how video is counted are not documented; a "low" resolution setting exists. Documented cautions: a choice always spreads probability over the options even when none fits (add a catch-all); adding sibling questions can shift the numbers slightly; thresholds need calibrating.

## What we want from you
1. For each pipeline step, say whether this kind of model is a good fit, a poor fit, or not worth it, and why in one or two sentences.
2. Your three best concrete uses. For each: exactly what media you would send (whole shot as video, a short clip, single frames, crops, how many), the exact wording of the question(s), how you would turn the probabilities into the answer the step needs (for example a frame index), and the most likely way it fails.
3. Since it returns no timestamps: the best way to localise an event to one frame using only yes/no, choice and score questions, and what it would cost in calls for a 6-second shot at 60 fps.
4. One use we have probably not thought of.
5. What you would test first, in one afternoon, and what result would make you drop the idea.

Be concrete and critical. Under 600 words.
