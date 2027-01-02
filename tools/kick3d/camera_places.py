"""From how many places the cameras of a run look. Replays from one camera are several shots, but one line of
sight: two of them do not check each other.

Whether two cameras are one place is decided by the chain's own count (`count_camera_positions` in
pipeline/workflows_run/run.py).
"""
from chain_steps import load_chain
from run_folder import Event, last_event_of_each_shot

Places = list[list[int]]  # the shots of each place


def solved_cameras(events: list[Event]) -> dict[int, Event]:
    """The camera event of every shot whose camera was accepted."""
    return {shot: event for shot, event in last_event_of_each_shot(events, "camera").items()
            if event.get("accepted")}


def places_of(events: list[Event], shots: list[int]) -> Places | None:
    """These shots put together by the place of their camera, or None if a camera is not in the run."""
    cameras = solved_cameras(events)
    positions = {shot: ((cameras.get(shot) or {}).get("camera") or {}).get("position") for shot in shots}
    if None in positions.values():
        return None
    places: Places = []
    for shot in shots:
        same = next((place for place in places if load_chain().count_camera_positions(
            [positions[place[0]], positions[shot]]) == 1), None)
        if same is None:
            places.append([shot])
        else:
            same.append(shot)
    return places


def say_places(shots: list[int], places: Places | None) -> str:
    """Such as "4 shots from 2 camera positions (2 and 8; 3 and 6)"."""
    if not shots:
        return "0 shots"
    number = "%d shot%s" % (len(shots), "" if len(shots) == 1 else "s")
    if places is None:
        return "%s (%s), camera positions not in this run" % (number, ", ".join(map(str, shots)))
    return "%s from %d camera position%s (%s)" % (
        number, len(places), "" if len(places) == 1 else "s",
        "; ".join(" and ".join(map(str, place)) for place in places))
