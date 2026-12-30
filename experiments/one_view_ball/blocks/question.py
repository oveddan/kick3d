def run_question(self, frames, help_given):
    """The question for one sheet. frames: how the sheet is laid out and the time of each frame. help_given: what else is
    known, in words, or nothing: then it is as plain a question as the post that started this."""
    plain = """These are frames of one football (soccer) broadcast, from one camera, in time order. Track the ball in 3D.

%s

The world, in metres: the origin is the middle of the goal line of the goal that is played at, on the grass. x points from that goal line into the pitch (the other goal line is at x = 105), y runs along the goal line (the touchlines are at y = -34 and y = +34), z is up from the grass. The goal is 7.32 m wide (y from -3.66 to +3.66) and 2.44 m high; the penalty area reaches x = 16.5 and y from -20.16 to +20.16. Seen from inside the pitch looking at that goal, y grows to the %s.

Give me x, y, z in metres of the ball's centre in each frame. A ball lying on the grass has z = 0.11."""
    text = plain % (frames["layout"], frames["y_grows_to"])
    if help_given:
        text += "\n\nWhat is known already. Use it, and work the place out from it rather than guessing:\n" + str(help_given)
    return {"question": text + """

Reply with strict JSON only, one entry a frame, in order: {"ball": [{"frame": 1, "x": number, "y": number, "z": number}, ...]}. If you cannot say for a frame, give null for x, y and z."""}
