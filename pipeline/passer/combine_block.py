"""The Python block of combine-scene.json. Numbers in, one scene on one clock out. It moves times and puts parts side by side; it computes no new 3D.
World: origin mid goal line, x into the pitch, y along the goal line, z up, metres. Time: seconds from the foot meeting the ball at the shot on goal."""


def combine(self, clocks, passer, scorer, ball_pass, ball_shot, cameras, quality):
    fps = float(clocks["fps"])
    # the pass clock's zero (the pass picture of the view with no shift), on the shot clock, once per view
    zeros = {}
    for v in clocks["views"]:
        zeros[str(v["shot"])] = ((v["pass_frame"] - v["pass_shift"]) - (v["shot_frame"] + v["shot_shift"])) * v["speed"] / fps
    zero = float(np.median(list(zeros.values())))
    trap = (clocks["trap_frame"] - clocks["trap_shot_frame"]) / fps

    def late(times):
        return [round(float(t) + zero, 4) for t in times]

    def middle(p, q):
        return None if p is None or q is None else [round((a + b) / 2, 3) for a, b in zip(p[:2], q[:2])]
    players = [
        dict(role="passer", times=late(passer["times"]), joints=passer["joints"], track=passer["track"]),
        dict(role="scorer", times=scorer["times"], joints=scorer["joints"], track=[None if j is None else middle(j[11], j[12]) for j in scorer["joints"]])]
    ball = [dict(t=round(p["t"] + zero, 4), xyz=p["xyz"], kind=p["kind"]) for p in ball_pass] + [dict(t=p["t"], xyz=p["xyz"], kind=p["kind"]) for p in ball_shot]
    gaps, order = [], sorted(b["t"] for b in ball)
    for a, b in zip(order, order[1:]):
        if b - a > 0.1:
            gaps.append([a, b])
    events = [dict(name="pass", t=round(zero, 4)), dict(name="trap", t=round(trap, 4)), dict(name="shot", t=0.0)]

    def near(times, t):
        i = int(np.argmin(np.abs(np.array(times) - t)))
        return i if abs(times[i] - t) < 0.03 else None

    def closest_ankle(player, t, xyz):
        i = near(player["times"], t)
        if i is None:
            return None
        e = {n: float(np.linalg.norm(np.array(player["joints"][i][k]) - np.array(xyz))) for n, k in (("left", 15), ("right", 16)) if player["joints"][i][k] is not None}
        n = min(e, key=e.get) if e else None
        return None if n is None else dict(ankle=n, metres=round(e[n], 3))
    flown = [b for b in ball if b["t"] < trap + 0.05]
    checks = dict(pass_time_by_view={k: round(z, 4) for k, z in zeros.items()}, pass_time_spread_s=round(max(zeros.values()) - min(zeros.values()), 4),
                  passer_ankle_to_ball_at_pass=closest_ankle(players[0], zero, flown[0]["xyz"]), scorer_ankle_to_ball_at_trap=closest_ankle(players[1], trap, flown[-1]["xyz"]),
                  ball_gaps_s=gaps, scorer_starts_at=scorer["times"][0], passer_ends_at=players[0]["times"][-1])
    scene = dict(units="metres, seconds", axes="origin mid goal line, x into the pitch, y along the goal line, z up", time_zero="foot meets ball at the shot on goal", joint_names=passer["names"],
                 players=players, ball=ball, events=events, cameras=cameras, quality=dict(quality, scene=checks))
    return {"scene": scene}
