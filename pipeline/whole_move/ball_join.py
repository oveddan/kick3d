"""Step 5 the quick way: the ball's path from what ball_tiles.py saw, then one closer look.

1. Every EVERY seconds: all places where the finds of two or more views meet. The pictures of two
   views are not of the same moment, so a find is put in between its picture and the next.
2. Out of those places the path that starts at the shot, does not go faster than a ball, leaves out
   few instants and does not run to and fro. No model is asked: this takes a second.
3. Every STEP_SECONDS all views are looked at once, round the path, all at the same time. Where that
   gives no place, SAM 3 looks too (`Search.fill`). Past the two ends of the path the ball is followed
   as ball_search.py does it.

Writes sightings.json and ball_rough.json as ball_search.py does.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import combinations, product
from typing import Any, NamedTuple

import clip  # noqa: F401
from shared import OUT, np
from ball_search import (
    FASTEST, POINT_ERROR, ROUGH_LIMIT, STEP_SECONDS, Search, write_sightings)
from ball_tiles import EVERY
from clip import CLIP
from file_io import read_json
from goal_look import agree, ball_width_in_pixels, could_be_ball
from ptz_track import transfer
from scene_types import BALL_DIAMETER
from views import (
    SHOTS, SightLine, distance_to_line, exact_frame, nearest_point_to_lines)

STEPS_APART = round(EVERY / STEP_SECONDS)
FASTEST_IN_PICTURE = 40.0  # metres a second that a find may move from one picture to the next
AT_ONCE, PARTS_AT_ONCE = 25, 3  # instants read together: more would not fit in memory
NEAR_SHOT = 1.2  # metres from the start to the ball at the shot: the start may be only his feet
ROUND_SHOT = 0.48  # seconds each way in which a second ball is looked for
ELSEWHERE = 2.0  # metres from the ball at the shot
ONE_PLACE = 0.3  # metres: two meetings nearer than this are one
HIGHEST = 15.0  # metres
FURTHEST_SKIP = 4  # instants of EVERY that the path may leave out in a row
# Before the shot it may cross a longer hole, but only onto three places that go on with its motion: from the way
# across the hole to the way through them the velocity never changes as much as in a kick, and they do not lie
# still somewhere else. Between the three there may be holes of the usual length. After the shot it may not: there
# it took wrong meetings behind the goal.
FURTHEST_SKIP_TO_RUN = 6  # instants
SAME_MOTION = 10.0  # m/s: a larger change is a clear kick (CLEAR_KICK of ball_track.py)
LIES_WITHIN = 0.5  # meters that the three places span if the ball lies still
COST_OF_SKIP = 1.0  # for each instant left out
COST_OF_TWO_VIEWS = 0.3  # for a place that only two views give
COST_OF_SPEED = 0.3  # for each instant, times (speed / the usual speed) squared
USUAL_SPEED, USUAL_AFTER_SHOT = 20.0, 30.0  # metres a second
ROUNDS_PAST_PATH = 8  # times that the ball is asked for past each end: one after the other, so slow
LOST_PAST_PATH = 0.4  # seconds without the ball before it is given up past the end of the path
REACH_CLOSER = 1.5  # metres from the path to the place of the closer look


class Place(NamedTuple):
    """Somewhere the ball may be at an instant."""

    where: Any
    views: int


Places = list[list[Place]]  # by instant from the shot outwards
Stop = tuple[int, int]  # one of them: the instant and the number there


def velocities(places: Places) -> dict[tuple[Stop, Stop], tuple[float, ...]]:
    """The straight way to every place from those further back that a path may come from, m/s. Worked out once:
    `runs_to` compares very many of them."""
    longest = max(FURTHEST_SKIP, FURTHEST_SKIP_TO_RUN)
    return {((number, index), before): tuple(
        ((place.where - places[before[0]][before[1]].where) / ((number - before[0]) * EVERY)).tolist())
            for number, of_step in enumerate(places) for index, place in enumerate(of_step)
            for before in stops_before(places, number, longest)}


def price_of_leg(instants: int, speed: float, usual: float) -> float:
    """What one leg of the path costs; without end if no ball is so fast."""
    if speed * instants * EVERY > POINT_ERROR + FASTEST * instants * EVERY:
        return np.inf
    return COST_OF_SKIP * (instants - 1) + COST_OF_SPEED * instants * (speed / usual) ** 2


def stops_before(places: Places, number: int, most: int, least: int = 0) -> list[Stop]:
    """The places nearer the shot, with `least` to `most` instants left out between."""
    return [(back, index) for back in range(max(0, number - 1 - most), number - least)
            for index in range(len(places[back]))]


def runs_to(places: Places, velocity: dict, last: Stop) -> list[list[Stop]]:
    """Over a longer hole: this place is the last of three that go on with the motion across it."""
    ways = []
    for middle in stops_before(places, last[0], FURTHEST_SKIP):
        for first in stops_before(places, middle[0], FURTHEST_SKIP):
            through = velocity[middle, first]
            if math.dist(velocity[last, middle], through) >= SAME_MOTION:
                continue
            run = [places[number][index].where for number, index in (first, middle, last)]
            lies_still = max(math.dist(one, other) for one, other in combinations(run, 2)) < LIES_WITHIN
            for start in stops_before(places, first[0], FURTHEST_SKIP_TO_RUN, FURTHEST_SKIP + 1):
                is_elsewhere = math.dist(run[0], places[start[0]][start[1]].where) > ELSEWHERE
                if math.dist(through, velocity[first, start]) < SAME_MOTION and not (lies_still and is_elsewhere):
                    ways.append([middle, first, start])
    return ways


class Joined(Search):
    """The search that starts from the finds in whole pictures."""

    def __init__(self) -> None:
        super().__init__()
        self.spare: list[Any] = []
        self.tiles = {shot: {int(frame): finds for frame, finds in read_json(
            OUT / ("tiles_%d.json" % shot)).items()} for shot in SHOTS}

    def lines_at(self, shot: int, step: int) -> list[tuple[SightLine, dict]]:
        """One view's finds as lines of sight at an instant between two of its pictures."""
        moment = exact_frame(shot, step * STEP_SECONDS)
        frame, cameras = int(round(moment)), self.cameras[shot]
        looked = sorted(self.tiles[shot])
        near = [*[each for each in looked if each <= moment][-1:],
                *[each for each in looked if each > moment][:1]]
        if frame not in cameras or len(near) < 2 or any(each not in cameras for each in near):
            return []
        camera, share = cameras[frame], (moment - near[0]) / (near[1] - near[0])
        carried = [[(transfer(cameras[each], camera, np.array([find["xy"]], float))[0], find)
                    for find in self.tiles[shot][each]] for each in near]
        pixels = []
        for first, second in product(*carried):
            most = FASTEST_IN_PICTURE * EVERY * first[1]["wide"] / BALL_DIAMETER
            if np.linalg.norm(first[0] - second[0]) < most:
                pixels.append(((1 - share) * first[0] + share * second[0], first[1]))
        return [(SightLine(np.array(camera.position), camera.rays(np.array(pixel)[None])[0]), find)
                for pixel, find in pixels]

    def places_at(self, step: int) -> list[Place]:
        """Everywhere the lines of two or more views meet, those of most views first."""
        lines = {shot: self.lines_at(shot, step) for shot in SHOTS}
        places: list[Place] = []
        for shot, other in combinations([shot for shot in SHOTS if lines[shot]], 2):
            for (line, find), (other_line, other_find) in product(lines[shot], lines[other]):
                place = nearest_point_to_lines([line, other_line])
                if not (distance_to_line(place, line) <= ROUGH_LIMIT
                        and distance_to_line(place, other_line) <= ROUGH_LIMIT
                        and -ROUGH_LIMIT < place[2] < HIGHEST
                        and self.has_size(shot, step, place, find)
                        and self.has_size(other, step, place, other_find)):
                    continue
                views = sum(any(distance_to_line(place, each) <= ROUGH_LIMIT for each, _ in of_shot)
                            for of_shot in lines.values())
                places.append(Place(place, views))
        places.sort(key=lambda each: -each.views)
        kept: list[Place] = []
        for place in places:
            if all(np.linalg.norm(place.where - other.where) > ONE_PLACE for other in kept):
                kept.append(place)
        return kept

    def has_size(self, shot: int, step: int, place: Any, find: dict) -> bool:
        """Whether a find is as wide as a ball there."""
        camera = self.cameras[shot][int(round(exact_frame(shot, step * STEP_SECONDS)))]
        return could_be_ball(find["conf"], find["wide"], ball_width_in_pixels(camera, place))

    def start(self) -> None:
        """The ball at the shot: the meeting nearest to the place the search was started from."""
        place = self.met[0]
        near = [each for each in self.places_at(0)
                if np.linalg.norm(each.where - place) < NEAR_SHOT]
        if near:
            most = max(each.views for each in near)
            self.met[0] = min((each.where for each in near if each.views == most),
                              key=lambda where: np.linalg.norm(where - place))

    def spare_balls(self) -> list[Any]:
        """Balls that lie still somewhere else while the shot is taken: behind the goal, by the line."""
        reach = round(ROUND_SHOT / STEP_SECONDS)
        others = [place.where for step in range(-reach, reach + 1, STEPS_APART)
                  for place in self.places_at(step)
                  if np.linalg.norm(place.where - self.met[0]) > ELSEWHERE]
        return [where for number, where in enumerate(others) if any(
            np.linalg.norm(where - other) < ONE_PLACE for other in others[number + 1:])]

    def join(self, last_step: int) -> None:
        """The cheapest path from the shot in one direction."""
        direction = 1 if last_step > 0 else -1
        usual = USUAL_AFTER_SHOT if direction > 0 else USUAL_SPEED
        steps = range(0, last_step + direction, direction * STEPS_APART)
        with ThreadPoolExecutor(4) as pool:
            places = [[Place(self.met[0], len(SHOTS))], *pool.map(self.places_at, steps[1:])]
        places = [[place for place in of_step if all(
            np.linalg.norm(place.where - spare) > ONE_PLACE for spare in self.spare)]
                  for of_step in places]
        cost = [[0.0]]
        came_by: list[list[list[tuple[int, int]]]] = [[[]]]  # the places gone through on the way, the nearest first
        velocity = velocities(places)
        for number in range(1, len(steps)):
            costs, ways = [], []
            for index, place in enumerate(places[number]):
                best, best_way, here = np.inf, [(0, 0)], (number, index)
                straight = [[stop] for stop in stops_before(places, number, FURTHEST_SKIP)]
                for way in straight + (runs_to(places, velocity, here) if direction < 0 else []):
                    price = cost[way[-1][0]][way[-1][1]]
                    for later, earlier in zip([here, *way], way):
                        price += price_of_leg(
                            later[0] - earlier[0], math.hypot(*velocity[later, earlier]), usual)
                    price += COST_OF_TWO_VIEWS * sum(places[at][which].views == 2 for at, which in way[:-1])
                    if price < best:
                        best, best_way = price, way
                costs.append(best + (COST_OF_TWO_VIEWS if place.views == 2 else 0.0))
                ways.append(best_way)
            cost.append(costs)
            came_by.append(ways)
        # The end: what is left out after it costs as much as anywhere else.
        ends = [(price + COST_OF_SKIP * (len(steps) - 1 - number), number, index)
                for number, costs in enumerate(cost) for index, price in enumerate(costs)]
        _, number, index = min(ends)
        while number:
            way = [(number, index), *came_by[number][index]]
            for at, which in way[:-1]:
                self.met[steps[at]] = places[at][which].where
            number, index = way[-1]
        self.tell(sorted((step for step in self.met if step * direction > 0), key=abs),
                  "back" if direction < 0 else "ahead")

    def path(self) -> dict[int, Any]:
        """Where to look at every instant between the two ends of the path."""
        known = sorted(self.met)
        return {step: np.array([np.interp(step, known, [self.met[each][axis] for each in known])
                                for axis in range(3)])
                for step in range(known[0], known[-1] + 1)}

    def look_closer(self) -> None:
        """Step 3. Only what this finds is kept."""
        guesses = self.path()
        self.met, steps = {}, sorted(guesses)
        parts = [steps[start:start + AT_ONCE] for start in range(0, len(steps), AT_ONCE)]

        def look_at(part: list[int]) -> dict:
            one = copy(self)
            one.pictures = {}
            one.read(part)
            return one.look({step: guesses[step] for step in part})

        with ThreadPoolExecutor(PARTS_AT_ONCE) as pool:
            for part, looks in zip(parts, pool.map(look_at, parts)):
                self.seen.update(looks)
                self.met.update(self.places_seen(looks, guesses))
                self.tell([step for step in part if step in self.met], "between")

    @staticmethod
    def places_seen(looks: dict, guesses: dict) -> dict:
        """Where the views agree, for the instants that were looked at."""
        places = {}
        for step, by_shot in looks.items():
            finds = {shot: look["found"] for shot, look in by_shot.items() if look["found"]}
            agreed = agree(finds, guesses[step], REACH_CLOSER, ROUGH_LIMIT)
            if agreed is not None:
                places[step] = agreed.place
        return places


def follow_on(path: Joined, last_step: int) -> Search:
    """From the end of the path on, as ball_search.py does it, with a search of its own."""
    direction = 1 if last_step > 0 else -1
    end = max(path.met, key=lambda step: step * direction)
    search = Search()
    search.longest_lost, search.most_rounds = LOST_PAST_PATH, ROUNDS_PAST_PATH
    search.met = {step: place for step, place in path.met.items() if abs(step - end) <= STEPS_APART * 3}
    print("from %.2f on:" % (end * STEP_SECONDS), search.follow(last_step, end))
    search.met = {step: place for step, place in search.met.items() if (step - end) * direction > 0}
    return search


def main() -> None:
    """Joins, looks closer, and writes what was seen."""
    search = Joined()
    search.start()
    search.spare = search.spare_balls()
    print("spare balls:", [np.round(where, 1).tolist() for where in search.spare])
    last_steps = [int(CLIP.earliest / STEP_SECONDS), int(CLIP.latest / STEP_SECONDS)]
    for last_step in last_steps:
        search.join(last_step)
    print("places from whole pictures:", len(search.met), "from %.2f to %.2f" % (
        min(search.met) * STEP_SECONDS, max(search.met) * STEP_SECONDS), flush=True)
    search.pool = ThreadPoolExecutor(16)
    with ThreadPoolExecutor(2) as pool:
        further = [pool.submit(follow_on, search_copy(search), last_step) for last_step in last_steps]
        search.look_closer()
        for each in further:
            found = each.result()
            search.met.update(found.met)
            search.seen.update({step: looks for step, looks in found.seen.items()
                                if step not in search.seen})
    search.fill("always")
    write_sightings(search)


def search_copy(search: Joined) -> Joined:
    """The path as it is now, for a search that goes on while this one changes its places."""
    made = object.__new__(Joined)
    made.met = dict(search.met)
    return made
