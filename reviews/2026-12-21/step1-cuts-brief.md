# Review wanted: making "video in, usable shots out" fully automatic

Answer in at most 400 words. Be concrete and critical. Say what you would do differently, what is missing, and what order you would build it in. Do not assume the plan is right.

## Context
A project rebuilds one footballer's kick in 3D from the several replay angles inside a broadcast highlight video (1080p, 25 to 60 fps, 2 to 3 minutes). Later steps solve each camera from pitch lines, sync the replays in time, find the player's joints in each angle and triangulate. This review is only about step 1: from the highlight video to the list of shots worth using. It should run as blocks in a commercial vision pipeline tool that processes video frame by frame, has no video data type (frames in, records out), supports custom Python blocks, and whose cloud does not guarantee memory between frames.

## What exists
- A cut detector. Each frame is shrunk to 64x36. A hard cut needs both the colour histogram and the grey picture to jump (histogram alone fires on lighting, grey alone on fast pans). A dissolve is declared when both ends of a ±0.1 s window differ and the frames between fit a per-pixel blend of the two ends (true dissolves score 0.13 to 0.40, pans and zooms 0.53 to 0.70, limit 0.45). Tested on two videos: all hand-marked cuts and dissolves found, none false. Three forms: per frame with memory, accumulate then finalise, whole clip in one call.
- Shot selection is manual: a person picks the shots showing the kick.
- A shot counts as usable if its camera can be solved from hand-marked pitch lines and passes checks (line reprojection error, held-out lines, known player points within 4% of player height). Shots showing two lines or fewer were dropped.
- Replay speed is found late, by fitting one ball flight through all shots using solved cameras (two shots ran at one third speed).

## Planned work (as issues)
1. Run the cut detector in the tool's cloud (whole-clip form, no memory between calls).
2. Output one record per shot (start, end, cut type); optionally split clips outside the tool.
3. Detect which shots show the action: track all players per shot in pitch coordinates and match across shots; or use the ball; or ask a video-capable model to label shots.
4. Score each shot's usefulness: player height in pixels, time in frame, occlusion, camera solvable, angle to the other shots.
5. Detect replay speed per shot early, from the picture alone, refined later by the ball fit.
6. Mask broadcast graphics (pixels that never change; replay wipes as cut markers).
7. Test on more videos from other broadcasters and sports.

## Questions
1. Is the cut detector design sound, or is there a standard method or model we should use instead? What will break it on other broadcasts (wipes, logo stings, picture-in-picture, flashes)?
2. For "which shots show the same action", which of the three ideas would you build first, and is there a better one?
3. What is missing from the list?
4. Which items are worth doing now and which are premature for a two-clip project?
