This is a contact sheet of ONE shot from a football (soccer) highlight video: 6 frames evenly spaced in time, tiles numbered 1..6, left to right then top to bottom.
The main action of the video is: <filled in from the overview call>
This shot is 11.4 seconds long and is number 4 of 14 in the video.

Reply with strict JSON only, no other text, with exactly these keys:
{"kind": "live" | "replay_main_action" | "other_action" | "celebration" | "crowd_bench" | "graphic" | "other",
 "shows_kick": true if the foot (or head) striking the ball in the MAIN action happens in this shot, else false,
 "framing": "wide" | "medium" | "tight",
 "pitch_lines_visible": "none" | "few" | "many",
 "main_player_visible_fraction": number 0..1, the share of the 6 tiles in which the main action's player is visible,
 "contact_tile": the tile 1..6 nearest the moment of ball contact of the main action, or null if it is not in this shot,
 "confidence": number 0..1,
 "reason": "at most 25 words"}
"live" is the original real-time broadcast of the main action; "replay_main_action" is any replay of it (slow motion or another angle).
"other_action" is play that is not the main action. If unsure whether a shot shows the main action, say so with a low confidence.
