This is a contact sheet of ONE shot from a football (soccer) highlight video: 6 frames evenly spaced in time, tiles numbered 1..6, left to right then top to bottom.
Describe only what this shot shows. You know nothing about the rest of the video; do not guess about it.

Reply with strict JSON only, no other text, with exactly these keys:
{"description": "factual, at most 40 words: who (kit colour, shirt number if readable) does what (type of kick or header, e.g. overhead kick, volley), where on the pitch, what happens to the ball",
 "kind": "live_play" | "replay" | "celebration" | "crowd_bench" | "graphic" | "other",
 "kick_visible": true if a shot on goal, or a kick or header at the ball, happens in this shot, else false,
 "framing": "wide" | "medium" | "tight",
 "pitch_lines_visible": "none" | "few" | "many",
 "main_player_visible_fraction": number 0..1, the share of the 6 tiles showing the player this shot is mostly about (0 if nobody in particular),
 "contact_tile": the tile 1..6 nearest the moment the foot or head strikes the ball for the most important kick in this shot, or null if there is none,
 "slow_motion": true if it looks like slow motion (a guess), else false,
 "confidence": number 0..1 in the description}
Say a goal was scored only if the frames show it.
