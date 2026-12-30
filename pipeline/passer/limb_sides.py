"""Puts left and right back where the arms or the legs of a finished motion have traded places.

The motion step (pipeline/live/sequence.py) follows the two legs through the window. Where they pass close to
each other it may go on with the wrong one, and come back where a joint is not seen. No single
instant looks wrong then, but the hips are turned against the shoulders, further than a body can.
The step looks at that once for the whole window (`name`). Here the same cue is weighed at every
instant, against what a sudden move of a joint costs in pipeline/live/sides.py. Used by long.py.
"""
import itertools

from shared import np  # first: it says where the next three are found
import body3d
import sequence
import sides
from scene_types import Body3D, JsonDict, Seconds, StoredBody, joints_as_array

# What can be exchanged at an instant: (the arms, the legs), 1 for exchanged.
EXCHANGES = tuple(itertools.product((0, 1), repeat=2))
# What an instant with exchanged arms or legs costs, so that nothing is exchanged without a reason;
# as the step's own cost of going against the names.
COST_OF_EXCHANGE = 0.1
FIRST_BODY_JOINT = 5  # of 17; those before it are the face
FIRST_KNEE = 13  # of 17; the ankles come after the knees
KNEES = [13, 14]
# Which joint to read for each of the 17.
AS_NAMED = body3d.order(0, 0).tolist()
LEGS_EXCHANGED = body3d.order(0, 1).tolist()
SHINS_EXCHANGED = AS_NAMED[:FIRST_KNEE] + LEGS_EXCHANGED[FIRST_KNEE:]


def undo_trades(motion: JsonDict) -> JsonDict:
    """The answer of `make` with the arms and legs exchanged where they had traded places.

    Everything it has for each joint is exchanged: the joints and the views that count for them. The
    toes are not there yet (toes.py makes them later), and its checks are of the motion as it was.
    """
    if not motion["joints"]:
        return motion
    return put_in_order(motion, orders_without_trades(motion["joints"], motion["times"]))


def put_in_order(motion: JsonDict, orders: list[list[int]]) -> JsonDict:
    """The motion with the joints of each instant, and the views that count for them, reordered."""
    return dict(motion, **{
        name: [[of_instant[joint] for joint in order]
               for of_instant, order in zip(motion[name], orders, strict=True)]
        for name in ("joints", "joint_views")})


def take_sides_of_legs(motion: JsonDict, other: JsonDict) -> JsonDict:
    """The motion with its knees and ankles exchanged where they lie on the other one's far side.

    other: the same stretch with left and right settled from all views together. The joints stay
    where they are. The hips are exchanged too where that turns them less against the shoulders.
    """
    if not motion["joints"] or not other["joints"]:
        return motion
    other_bodies = dict(zip(other["times"], other["joints"]))
    return put_in_order(motion, [
        order_of_legs(joints_as_array(body), joints_as_array(other_bodies[seconds]))
        if seconds in other_bodies else AS_NAMED
        for body, seconds in zip(motion["joints"], motion["times"])])


def order_of_legs(body: Body3D, other: Body3D) -> list[int]:
    """Which joint of the body to read for each of the 17, so that its legs are as the other's.

    With only one knee known there is nothing to tell an exchange by, and it stays as it was.
    """
    if np.isnan([body[KNEES], other[KNEES]]).any():
        return AS_NAMED
    if distance_of_shins(body[LEGS_EXCHANGED], other) >= distance_of_shins(body, other):
        return AS_NAMED
    return order_with_legs_exchanged(body)


def order_with_legs_exchanged(body: Body3D) -> list[int]:
    """Which joint to read for each of the 17 to exchange the knees and ankles.

    The hips are exchanged too where that turns them less against the shoulders.
    """
    if cost_of_body(body[LEGS_EXCHANGED]) < cost_of_body(body[SHINS_EXCHANGED]):
        return LEGS_EXCHANGED
    return SHINS_EXCHANGED


def distance_of_shins(body: Body3D, other: Body3D) -> float:
    """Metres between the knees and ankles of two bodies, added up over those that both have."""
    return float(np.nansum(np.linalg.norm(body[FIRST_KNEE:] - other[FIRST_KNEE:], axis=1)))


def orders_without_trades(bodies: list[StoredBody], times: list[Seconds]) -> list[list[int]]:
    """For each instant, which joint of the motion to read for each of the 17.

    The cheapest way through all instants is taken (Viterbi).
    """
    orders = [body3d.order(arms, legs) for arms, legs in EXCHANGES]
    last_seen = np.full((len(EXCHANGES), sequence.JOINT_COUNT, 3), np.nan)
    last_times = np.full(sequence.JOINT_COUNT, np.nan)
    cost = np.zeros(len(EXCHANGES))
    best_before = []
    for stored_body, seconds in zip(bodies, times):
        body = joints_as_array(stored_body)
        ways = np.stack([body[order] for order in orders])
        # rows: the exchange here; columns: the exchange before
        costs = cost[None] + jump_costs(ways, last_seen, seconds - last_times)
        best_before.append(costs.argmin(1))
        cost = costs.min(1) + np.array([cost_of_body(way) for way in ways])
        cost += [COST_OF_EXCHANGE * sum(exchange) for exchange in EXCHANGES]
        last_seen, last_times = remember(ways, last_seen[best_before[-1]], last_times, seconds)
    chosen = [int(cost.argmin())]
    for before in reversed(best_before[1:]):
        chosen.append(int(before[chosen[-1]]))
    return [orders[exchange].tolist() for exchange in reversed(chosen)]


def jump_costs(ways: np.ndarray, last_seen: np.ndarray, waits: np.ndarray) -> np.ndarray:
    """What the joints' jumps cost from every exchange before to every exchange here.

    ways, last_seen: (exchanges, joints, 3) metres. waits: seconds since each joint was last seen.
    """
    sixtieths = np.maximum(1.0, waits * sequence.STEP_RATE)
    jumps = np.linalg.norm(ways[:, None] - last_seen[None], axis=-1) / sixtieths ** 0.5
    costs = np.minimum((jumps / sides.PUSH) ** 2, sides.PUSH_MOST)
    return np.nansum(costs[..., FIRST_BODY_JOINT:], axis=-1)


def cost_of_body(body: Body3D) -> float:
    """What it costs that the hips are turned against the shoulders: 0 to 1, times its weight."""
    turn = body3d.twist([None if np.isnan(joint[0]) else joint for joint in body])
    return 0.0 if turn is None else max(0.0, -turn)


def remember(
        ways: np.ndarray, last_seen: np.ndarray, last_times: np.ndarray,
        seconds: Seconds) -> tuple[np.ndarray, np.ndarray]:
    """Where each joint was seen last, for every exchange, and when, this instant included."""
    is_seen = ~np.isnan(ways[..., 0])
    return (
        np.where(is_seen[..., None], ways, last_seen),
        np.where(is_seen.all(0), seconds, last_times))
