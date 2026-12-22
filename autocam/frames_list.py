"""Which frames are tested: every contact frame, plus 6 spread over the frames of the shot that have a hand camera not rated 'fail'."""
import json, numpy as np
from shots import CONTACT, HERE, hand, offsets
def build():
    out = []
    for (c, s), n in CONTACT.items():
        ok = [o for o in offsets(c, s) if hand(c, s, o)[0] is not None and hand(c, s, o)[1] in ("good", "weak")]
        pick = sorted({ok[i] for i in np.linspace(0, len(ok) - 1, 6).round().astype(int)} - {0})
        out += [dict(clip=c, shot=s, off=o, frame=n + o, contact=o == 0, verdict=hand(c, s, o)[1]) for o in [0] + pick]
    return out
if __name__ == "__main__":
    L = build(); (HERE / "work/frames.json").write_text(json.dumps(L, indent=0)); print(len(L))
    from shots import frame
    for e in L: frame(e["clip"], e["frame"])
    for (c, s) in CONTACT: print(c, s, [(e["off"], e["verdict"]) for e in L if (e["clip"], e["shot"]) == (c, s)])
