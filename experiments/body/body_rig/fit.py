"""One MHR rig fitted to the kicker over a whole clip, with Meta's Momentum.

    experiments/body/body_rig/.venv/bin/python experiments/body/body_rig/fit.py RUN_FOLDER_OR_EVENTS --out FILE

Reads the `motion.json` of a finished live run (what the motion step was given, and what it
answered), writes one JSON file. No network, no other model.

Momentum gives the rig, the pose the fit starts from (its Gauss-Newton solver), and at every round
how the joints in the pictures, the joint limits and the feet on the grass change with each
parameter. The step over all instants at once is in banded.py, which says why.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pymomentum.solver2 as solver2
from numpy.typing import NDArray

FOLDER = Path(__file__).resolve().parent
# the loader of the stored runs is shared with the home-made solver
LOADER = Path(os.environ.get("BODY_RIG_LOADER", FOLDER.parents[2] / "pipeline/body_solver"))
sys.path[:0] = [str(FOLDER), str(LOADER)]
from evidence import (MIRRORED_ARMS, MIRRORED_LEGS, PLACES_APART, Cameras,  # noqa: E402
                      ViewEvidence, body_from_event, fill_over_time, views_from_motion)
from banded import Sums  # noqa: E402
from names import MEMBERS, settle, undistorted  # noqa: E402
from rig import ROOT, POINT_NAMES, Frames, Numbers, Rig, frames_from_points  # noqa: E402

MIRRORED = {"arms": MIRRORED_ARMS, "legs": MIRRORED_LEGS}

# Pictures: how far a good view is off a joint, metres at the player, and at least so many pixels.
USUAL_MISS, MISS_IN_PIXELS = 0.03, 1.5
VAGUER = np.array([2, 2, 2, 2, 2, 1.3, 1.3, 1, 1, 1, 1, 1.5, 1.5, 1, 1, 1, 1, 1.5, 1.5])
STEADY_TAIL = 4.0       # the same for changes of speed
TAIL = 2.0              # usual misses; beyond this (6 cm; 6 to 20 px here) a joint pulls less
NAMES_COST = 2.0        # to go against the pose model's left and right
TRUSTED_MISS, LEAST_TRUST = 0.03, 0.2
AGREES, PICTURE_NEAR = 0.10, 1.55       # metres, instants: this picture has seen this joint

# Usual change of speed: radians a second squared; the root's place in metres a second squared.
TURN_CHANGE, ROOT_CHANGE, LIMB_CHANGE = 100.0, 25.0, 200.0
KICK_WINDOW = 0.10      # seconds before contact in which the faster ankle is the kicking one
# How far a parameter usually is from the neutral pose, radians. Only wide for the limbs.
SPREAD = {"spine": 0.35, "neck": 0.35, "clavicle": 0.2, "uparm_twist": 1.0, "uparm": 1.5,
          "elbow": 1.5, "upleg_twist": 0.5, "upleg": 1.5, "knee": 2.0, "lowleg_twist": 0.25,
          "foot_bend": 0.6, "foot_lean0": 0.25}
SIZE_SPREAD = 0.4       # rig units of 10 cm: a player's bone differs so much from the scaled rig
LIMIT_SOFTNESS = 0.05   # radians outside a joint limit that count as one usual miss
GRASS_SOFTNESS = 0.03   # metres under the grass that count as one usual miss
LOWEST = {15: 0.05, 16: 0.05, 17: 0.0, 18: 0.0, 19: 0.0, 20: 0.0}    # metres above the grass
RIG_UNIT = 10.0         # centimetres a unit of the root's place

WIDE = (10.0, 10.0, 6.0, 6.0, 4.0, 3.0)      # usual misses, see TAIL
FIRST_ROUNDS, LAST_ROUNDS = 6, 30
SETTLED = 0.0005        # part of the cost: a smaller gain ends the rounds
# a start that is tidied first: limbs off their middle length by this part, seconds of evening
LIMBS = ((5, 7), (6, 8), (7, 9), (8, 10), (11, 13), (12, 14), (13, 15), (14, 16))
WRONG_LENGTH, EVENING = 0.15, 0.02
STARTS_FINISHED = 2     # of the starts, the cheapest so many are followed to the end
MOST_SHIFT, USUAL_SHIFT = 1.5, 0.5     # pictures: how far the clock of a view may be off
FIRST_DAMPING, LEAST_DAMPING, MOST_DAMPING = 1e-2, 1e-6, 1e4


@dataclass
class Options:
    """What can be switched off, to see what it brings."""

    sizes: bool = True
    smooth: bool = True
    shift_clocks: bool = True


@dataclass
class State:
    """One body over the clip."""

    frames: Frames
    parameters: Numbers                     # (instants, parameters)
    exchanged: list[dict[str, NDArray]]     # by view: which pictures are named against the model
    late: Numbers                           # (views,): instants added to the clock of each view
    cost: float = np.inf


@dataclass
class Fit:
    """The pictures of one player and the rig that is fitted to them."""

    rig: Rig
    views: list[ViewEvidence]
    times: Numbers
    options: Options = field(default_factory=Options)

    def __post_init__(self) -> None:
        self.step = float(self.times[1] - self.times[0])
        self.count = len(self.times)
        self.tail = TAIL
        self.trust = np.ones(len(self.views))
        self.targets = [undistorted(view, view.pixels) for view in self.views]
        names = self.rig.names
        self.is_pose = ~self.rig.is_size
        self.root = np.array([self.rig.place[name] for name in ROOT])
        self.spread = np.array([self.spread_of(name) for name in names])
        self.limits = solver2.LimitErrorFunction(self.rig.character,
                                                 weight=0.1 / LIMIT_SOFTNESS ** 2)

    @staticmethod
    def spread_of(name: str) -> float:
        """Radians or rig units that a parameter usually is from rest; endless for the root."""
        if name.startswith("root"):
            return 1e4
        if name.startswith("scale"):
            return 1e4                      # held once, not at every instant: see `add_sizes`
        bare = name[2:] if name[1] == "_" else name
        return SPREAD[max((key for key in SPREAD if bare.startswith(key)), key=len)]

    # The pictures -----------------------------------------------------------------------------

    def moments(self, number: int, late: Numbers) -> tuple[NDArray[np.int64], Numbers]:
        """For the pictures of one view: the instant before each, and the part of the way to the
        next."""
        place = (self.views[number].times - self.times[0]) / self.step + late[number]
        place = np.clip(place, 0, self.count - 1)
        earlier = np.minimum(place.astype(int), self.count - 2)
        return earlier, place - earlier

    def share(self, number: int) -> Numbers:
        """One over how many pictures of the view fall on the same instant: a slow replay has more
        pictures, not more to say."""
        view = self.views[number]
        nearest = np.clip(np.round((view.times - self.times[0]) / self.step), 0,
                          self.count - 1).astype(int)
        return 1 / np.bincount(nearest)[nearest]

    def at_pictures(self, number: int, points: Numbers, late: Numbers) -> Numbers:
        """World points at the times of one view's pictures, (pictures, points, 3)."""
        earlier, part = self.moments(number, late)
        part = part[:, None, None]
        return points[earlier] * (1 - part) + points[earlier + 1] * part

    def straight(self, number: int, points: Numbers) -> Numbers:
        """Pixels from the picture's centre through a lens without bend."""
        cameras = self.views[number].cameras
        inside = np.einsum("pab,pjb->pja", cameras.rotation, points - cameras.position[:, None])
        return cameras.focal[:, None, None] * inside[..., :2] / np.maximum(inside[..., 2:], 0.5)

    def misses(self, number: int, points: Numbers, exchanged: dict[str, NDArray], late: Numbers):
        """For one view: pixels off (pictures, 19), pixels a usual miss is, how sure, what was
        read, pixels a metre, and where the body is."""
        view = self.views[number]
        here = self.at_pictures(number, points, late)
        order = np.tile(np.arange(19), (len(view.times), 1))
        for group, which in exchanged.items():
            order[np.ix_(which, MEMBERS[group])] = MIRRORED[group][MEMBERS[group]]
        rows = np.arange(len(order))[:, None]
        off = np.linalg.norm(self.straight(number, here[:, :19])
                             - self.targets[number][rows, order], axis=-1)
        scale = view.cameras.pixels_per_metre(here[:, 11:13].mean(1))
        usual = np.hypot(USUAL_MISS * scale, MISS_IN_PIXELS)[:, None] * VAGUER
        sure = np.minimum(view.confidence[rows, order] * view.score * self.trust[number], 1)
        return off, usual, sure, order, scale, here

    def choose_names(self, points: Numbers, late: Numbers) -> list[dict[str, NDArray]]:
        """The naming of every picture that lies nearer to the body."""
        chosen = []
        for number, view in enumerate(self.views):
            costs = {}
            for way in (False, True):
                every = {group: np.full(len(view.times), way) for group in MEMBERS}
                off, usual, sure, *_ = self.misses(number, points, every, late)
                costs[way] = heavy_tail((off / usual) ** 2) * sure
            chosen.append({group: costs[True][:, members].sum(1) + NAMES_COST
                           < costs[False][:, members].sum(1)
                           for group, members in MEMBERS.items()})
        return chosen

    # One round --------------------------------------------------------------------------------

    def sums(self, state: State) -> Sums:
        """All misses at one state, and how they change with every unknown."""
        sums = Sums(self.count, int(self.is_pose.sum()), int(self.rig.is_size.sum())
                    + len(self.views))
        world = state.frames.to_world(self.rig.points(state.parameters))
        for number in range(len(self.views)):
            self.add_view(sums, state, number, world)
        self.add_limits(sums, state)
        if self.options.smooth:
            self.add_steadiness(sums, state)
        sizes = int(self.rig.is_size.sum())
        own = np.arange(sizes)
        spread = SIZE_SPREAD if self.options.sizes else 1e-4
        sums.corner[own, own] += 1 / spread ** 2
        sums.corner_pull[:sizes] -= state.parameters[0, self.rig.is_size] / spread ** 2
        # every clock may move, each pulled weakly to where the chain put it: no view is the right
        # one, and the pull keeps the whole kick from drifting in time
        clocks = np.arange(sizes, sizes + len(self.views))
        usual = USUAL_SHIFT if self.options.shift_clocks else 1e-4
        sums.corner[clocks, clocks] += 1 / usual ** 2
        sums.corner_pull[clocks] -= state.late / usual ** 2
        return sums

    def add_view(self, sums: Sums, state: State, number: int, world: Numbers) -> None:
        """The joints in the pictures of one view. Momentum says how each projected joint moves
        with the pose of the instant before and of the instant after the picture."""
        view, frames, rig = self.views[number], state.frames, self.rig
        off, usual, sure, order, _, here = self.misses(number, world, state.exchanged[number],
                                                       state.late)
        weight = np.sqrt(sure * self.share(number)[:, None]
                         / (1 + (off / usual / self.tail) ** 2)) / usual
        rows = np.arange(len(order))[:, None]
        miss = (self.targets[number][rows, order] - self.straight(number, here[:, :19]))
        miss = (miss * weight[..., None]).reshape(len(order), -1)
        earlier, part = self.moments(number, state.late)
        slopes = []
        for later, share in ((0, 1 - part), (1, part)):
            instant = earlier + later
            slope = np.zeros((len(order), 38, len(rig.names)))
            matrices = self.matrices(view.cameras, frames, instant)
            for picture, at in enumerate(instant):
                term = solver2.ProjectionErrorFunction(rig.character)
                term.add_constraints(np.repeat(matrices[picture][None], 19, 0),
                                     np.zeros((19, 2), np.float32), rig.parents[:19],
                                     rig.offsets[:19], np.ones(19, np.float32))
                _, found = term.get_jacobian(state.parameters[at].astype(np.float32))
                slope[picture] = found[:38]
            slopes.append(slope * share[:, None, None]
                          * np.repeat(weight, 2, 1)[..., None])
        border = np.zeros((len(order), 38, sums.corner.shape[0]))
        sizes = int(rig.is_size.sum())
        border[..., :sizes] = (slopes[0] + slopes[1])[..., rig.is_size]
        speed = (self.straight(number, world[earlier + 1][:, :19])
                 - self.straight(number, world[earlier][:, :19]))
        border[..., sizes + number] = (speed * weight[..., None]).reshape(len(order), -1)
        poses = [slope[..., self.is_pose] for slope in slopes]
        for later, pose in enumerate(poses):
            turned = pose.transpose(0, 2, 1)
            np.add.at(sums.blocks[0], earlier + later, turned @ pose)
            np.add.at(sums.pull, earlier + later, (turned @ miss[..., None])[..., 0])
            np.add.at(sums.side, earlier + later, turned @ border)
        np.add.at(sums.blocks[1], earlier, poses[1].transpose(0, 2, 1) @ poses[0])
        turned = border.transpose(0, 2, 1)
        sums.corner += (turned @ border).sum(0)
        sums.corner_pull += (turned @ miss[..., None]).sum(0)[:, 0]

    def add_limits(self, sums: Sums, state: State) -> None:
        """Joint limits, the usual pose, and feet above the grass: Momentum's own terms."""
        rest = np.zeros(len(self.rig.names), np.float32)
        usual = solver2.ModelParametersErrorFunction(
            self.rig.character, rest, weights=(np.sqrt(10) / self.spread).astype(np.float32))
        sizes = int(self.rig.is_size.sum())
        for instant in range(self.count):
            function = solver2.SkeletonSolverFunction(
                self.rig.character, [self.limits, usual, self.grass(state.frames, instant)])
            miss, slope = function.get_jacobian(state.parameters[instant].astype(np.float32))
            miss, slope = np.asarray(miss, float).ravel(), np.asarray(slope, float)
            pose, size = slope[:, self.is_pose], slope[:, self.rig.is_size]
            sums.blocks[0, instant] += pose.T @ pose
            sums.pull[instant] -= pose.T @ miss
            sums.side[instant, :, :sizes] += pose.T @ size
            sums.corner[:sizes, :sizes] += size.T @ size
            sums.corner_pull[:sizes] -= size.T @ miss

    def add_steadiness(self, sums: Sums, state: State) -> None:
        """Changes of speed: how far a value is off the middle of its neighbours in time. It asks
        nothing of a movement whose speed changes evenly."""
        off, usual = (values[:, self.is_pose] for values in self.unsteady(state))
        hold = 1 / usual ** 2 / (1 + (off / usual / STEADY_TAIL) ** 2)
        hold[[0, -1]] = 0
        turns = np.tile(np.eye(off.shape[1]), (self.count, 1, 1))
        places = [np.flatnonzero(self.is_pose).searchsorted(part)
                  for part in (self.root[:3], self.root[3:])]
        for part in places:
            turns[np.ix_(range(self.count), part, part)] = state.frames.turn
        shares = (-0.5, 1.0, -0.5)
        for middle in range(1, self.count - 1):
            moves = [share * turns[middle + beside - 1] for beside, share in enumerate(shares)]
            held = [move.T * hold[middle] for move in moves]
            for one in range(3):
                sums.pull[middle + one - 1] -= held[one] @ off[middle]
                for other in range(one + 1):
                    sums.blocks[one - other, middle + other - 1] += held[one] @ moves[other]

    def moved(self, state: State, step: Numbers, border: Numbers) -> State:
        """The state after a step, with every instant's frame laid on its pelvis again."""
        parameters = state.parameters.copy()
        parameters[:, self.is_pose] += step
        sizes = int(self.rig.is_size.sum())
        parameters[:, self.rig.is_size] += border[:sizes]
        late = np.clip(state.late + border[sizes:], -MOST_SHIFT, MOST_SHIFT)
        frames, parameters = self.rig.rebase(state.frames, parameters)
        return State(frames, parameters, state.exchanged, late)

    @staticmethod
    def matrices(cameras: Cameras, frames: Frames, instant: NDArray) -> NDArray[np.float32]:
        """(pictures, 3, 4): from the rig's space at each picture's instant to pixels."""
        turn = cameras.rotation @ frames.turn[instant]
        shift = np.einsum("pab,pb->pa", cameras.rotation,
                          frames.middle[instant] - cameras.position) / frames.metres
        matrix = np.concatenate([turn, shift[..., None]], -1)
        matrix[:, :2] *= cameras.focal[:, None, None]
        return matrix.astype(np.float32)

    def grass(self, frames: Frames, instant: int) -> Any:
        """Feet do not go under the pitch."""
        rig, points = self.rig, np.array(list(LOWEST))
        term = solver2.PlaneErrorFunction(rig.character, above=True,
                                          weight=(frames.metres / GRASS_SOFTNESS) ** 2
                                          / self.plane_factor())
        up = np.tile(frames.turn[instant][2], (len(points), 1)).astype(np.float32)
        height = (np.array(list(LOWEST.values())) - frames.middle[instant, 2]) / frames.metres
        term.add_constraints(up, height.astype(np.float32), rig.parents[points],
                             rig.offsets[points])
        return term

    _plane_factor: float | None = None

    def plane_factor(self) -> float:
        """What Momentum multiplies a squared plane miss of one centimetre by."""
        if Fit._plane_factor is None:
            term = solver2.PlaneErrorFunction(self.rig.character, above=True)
            rest = self.rig.rest_root
            term.add_constraints(np.array([[0, 1, 0]], np.float32),
                                 np.array([rest[1] + 1], np.float32),
                                 np.array([self.rig.joint_names.index("root")], np.int32),
                                 np.zeros((1, 3), np.float32))
            Fit._plane_factor = term.get_error(np.zeros(len(self.rig.names), np.float32))
        return Fit._plane_factor

    def unsteady(self, state: State) -> tuple[Numbers, Numbers]:
        """How far every parameter is off the middle of its neighbours in time, and how far it
        usually is. The root's six are along the world's axes, where neighbours can be compared."""
        frames, parameters = state.frames, state.parameters
        off = np.zeros_like(parameters)
        off[1:-1] = parameters[1:-1] - (parameters[2:] + parameters[:-2]) / 2
        roots = frames.to_world(np.tile(self.rig.rest_root, (self.count, 1, 1)))[:, 0]
        away, turn = np.zeros((self.count, 3)), np.zeros((self.count, 3))
        away[1:-1] = roots[1:-1] - (roots[2:] + roots[:-2]) / 2
        back = np.swapaxes(frames.turn, 1, 2)
        turn[1:-1] = -(rotation_vector(back[1:-1] @ frames.turn[2:])
                       + rotation_vector(back[1:-1] @ frames.turn[:-2])) / 2
        off[:, self.root[:3]] = away / frames.metres / RIG_UNIT
        off[:, self.root[3:]] = np.einsum("tab,tb->ta", frames.turn, turn)
        change = np.full(len(self.rig.names), TURN_CHANGE)
        change[self.root[:3]] = ROOT_CHANGE / frames.metres / RIG_UNIT
        for name, place in self.rig.place.items():
            if name[1] == "_":
                change[place] = LIMB_CHANGE
        usual = np.tile(change * self.step ** 2 / 2, (self.count, 1))
        return off, usual

    def cost(self, state: State) -> float:
        """The heavy-tailed cost of the pictures, the naming, the limits and the spread."""
        world = state.frames.to_world(self.rig.points(state.parameters))
        total = 0.0
        for number in range(len(self.views)):
            off, usual, sure, *_ = self.misses(number, world, state.exchanged[number],
                                                state.late)
            total += (heavy_tail((off / usual) ** 2, self.tail) * sure
                      * self.share(number)[:, None]).sum()
            total += NAMES_COST * sum((which * self.share(number)).sum()
                                      for which in state.exchanged[number].values())
        total += ((state.parameters / self.spread) ** 2).sum()
        total += ((state.parameters[0, self.rig.is_size] / SIZE_SPREAD) ** 2).sum()
        if self.options.smooth:
            off, usual = self.unsteady(state)
            unsteady = heavy_tail((off / usual)[1:-1][:, ~self.rig.is_size] ** 2, STEADY_TAIL)
            total += unsteady.sum()
        total += sum(self.limits.get_error(row.astype(np.float32)) for row in state.parameters)
        total += sum(self.grass(state.frames, instant).get_error(row.astype(np.float32))
                     for instant, row in enumerate(state.parameters))
        total += ((state.late / USUAL_SHIFT) ** 2).sum()
        return float(total)

    # Starting -----------------------------------------------------------------------------------

    def start(self, points: Numbers, exchanged: list[dict[str, NDArray]]) -> State:
        """The rig laid on settled 3D points, outwards from the instant that is held best; every
        instant starts from its neighbour's pose."""
        rig = self.rig
        known = ~np.isnan(points[..., 0])
        filled = fill_over_time(self.times, points)
        for toe in (17, 18):
            if np.isnan(filled[:, toe]).any():
                filled[:, toe] = filled[:, toe - 2]
        if np.isnan(filled[:, 5:]).any():
            raise ValueError("a joint is never seen by two views")
        frames = frames_from_points(rig, filled, size_from_points(rig, points))
        targets = frames.to_rig(filled[:, :19])
        parameters = np.zeros((self.count, len(rig.names)))
        used = np.arange(5, 19)
        first = int(np.argmax(np.where(np.abs(self.times) <= 0.4, known[:, 5:19].sum(1), -1)
                              - np.abs(self.times)))
        rest = solver2.ModelParametersErrorFunction(
            rig.character, np.zeros(len(rig.names), np.float32),
            weights=(np.sqrt(10) / np.where(rig.is_size, 1e-3, self.spread)).astype(np.float32))
        solver_options = solver2.GaussNewtonSolverOptions()
        solver_options.max_iterations, solver_options.do_line_search = 15, True

        def lay(instant: int, guess: Numbers) -> tuple[Numbers, float]:
            term = solver2.PositionErrorFunction(rig.character, alpha=0.0, c=8.0,
                                                 weight=4.0)
            weight = np.where(known[instant, used], 1.0, 0.1)
            if np.linalg.norm(targets[instant, 17] - targets[instant, 15]) < 1:
                weight[used >= 17] = 0
            term.add_constraints(rig.parents[used], offset=rig.offsets[used],
                                 target=targets[instant, used].astype(np.float32),
                                 weight=weight.astype(np.float32))
            function = solver2.SkeletonSolverFunction(rig.character, [term, self.limits, rest])
            solver = solver2.GaussNewtonSolver(function, solver_options)
            answer = np.asarray(solver.solve(guess.astype(np.float32)), float).ravel()
            if not np.isfinite(answer).all():
                return guess, np.inf
            return answer, function.get_error(answer.astype(np.float32))

        bent = np.zeros(len(rig.names))
        for name, value in (("knee_bend", 1.2), ("upleg_rz", -0.6), ("elbow_bend", 0.5)):
            bent[[rig.place["l_" + name], rig.place["r_" + name]]] = value
        guesses = [np.zeros(len(rig.names)), bent]
        for order in (range(first, self.count), range(first - 1, -1, -1)):
            for instant in order:
                beside = instant - 1 if order.step > 0 else instant + 1
                near = [] if instant == first else [parameters[beside]]
                parameters[instant] = min((lay(instant, guess) for guess in guesses + near),
                                          key=lambda pair: pair[1])[0]
        parameters[:, rig.is_size] = 0
        moved, parameters = rig.rebase(frames, parameters)
        return State(moved, parameters, exchanged, np.zeros(len(self.views)))

    def improve(self, state: State, rounds: int, wide: tuple[float, ...] = ()) -> State:
        """Damped steps until nothing is gained (Levenberg-Marquardt). `wide`: tails of the first
        rounds, in which joints far off still pull, so that an instant that starts wrong can come
        over."""
        damping = FIRST_DAMPING
        for tail in (*wide, *[TAIL] * rounds):
            if tail != self.tail or not np.isfinite(state.cost):
                self.tail = tail
                state = replace(state, cost=self.cost(state))
            sums, before = self.sums(state), state.cost
            while damping < MOST_DAMPING:
                tried = self.moved(state, *sums.step(damping))
                tried.cost = self.cost(tried)
                if tried.cost <= state.cost:
                    damping, state = max(damping / 5, LEAST_DAMPING), tried
                    break
                damping *= 6
            else:
                damping = FIRST_DAMPING
            points = state.frames.to_world(self.rig.points(state.parameters))
            named = replace(state, exchanged=self.choose_names(points, state.late))
            named.cost = self.cost(named)
            if named.cost < state.cost:
                state = named
            if tail == TAIL and before - state.cost < SETTLED * before:
                break
        self.tail = TAIL
        return replace(state, cost=self.cost(state))

    def kicking_leg(self, state: State) -> str:
        """The leg whose ankle is fastest just before contact."""
        ankles = state.frames.to_world(self.rig.points(state.parameters))[:, 15:17]
        speed = np.linalg.norm(np.diff(ankles, axis=0), axis=-1) / self.step
        near = (self.times[1:] > -KICK_WINDOW) & (self.times[1:] <= self.step)
        return ("left", "right")[int(speed[near].max(0).argmax())]

    def weigh_views(self, state: State) -> None:
        """A view whose middle miss is large counts for less."""
        world = state.frames.to_world(self.rig.points(state.parameters))
        for number, view in enumerate(self.views):
            off, _, sure, _, scale, _ = self.misses(number, world, state.exchanged[number],
                                                    state.late)
            own = np.where(sure > 0, off / scale[:, None], np.nan)[:, 5:17]
            self.trust[number] = np.clip(TRUSTED_MISS / max(np.nanmedian(own), 1e-3),
                                         LEAST_TRUST, 1)

    def views_that_saw(self, state: State) -> NDArray[np.int64]:
        """(instants, 19): from how many places a picture near in time has the joint where the
        body has it."""
        world = state.frames.to_world(self.rig.points(state.parameters))
        places: list[Numbers] = []
        seen: list[NDArray] = []
        for number, view in enumerate(self.views):
            off, _, sure, _, scale, _ = self.misses(number, world, state.exchanged[number],
                                                    state.late)
            agrees = (sure > 0) & (off / scale[:, None] < AGREES)
            place = (view.times - self.times[0]) / self.step + state.late[number]
            near = np.abs(place[:, None] - np.arange(self.count)) <= PICTURE_NEAR
            here = (near[:, :, None] & agrees[:, None]).any(0)
            same = [row for row, other in enumerate(places)
                    if np.linalg.norm(other - view.place) < PLACES_APART]
            if same:
                seen[same[0]] = seen[same[0]] | here
            else:
                places.append(view.place)
                seen.append(here)
        return np.sum(seen, 0)


def heavy_tail(squared: Numbers, tail: float = TAIL) -> Numbers:
    """What a squared miss costs (Cauchy): itself when small, hardly more when large."""
    return tail ** 2 * np.log1p(squared / tail ** 2)


def rotation_vector(turns: Numbers) -> Numbers:
    """Rotation vectors (count, 3) of rotation matrices (count, 3, 3), for turns under 180
    degrees."""
    vector = np.stack([turns[:, 2, 1] - turns[:, 1, 2], turns[:, 0, 2] - turns[:, 2, 0],
                       turns[:, 1, 0] - turns[:, 0, 1]], 1) / 2
    sine = np.linalg.norm(vector, axis=1)
    angle = np.arctan2(sine, (np.trace(turns, axis1=1, axis2=2) - 1) / 2)
    return vector * (angle / np.maximum(sine, 1e-9))[:, None]


def size_from_points(rig: Rig, points: Numbers) -> float:
    """How much larger than the rig the player is: the middle over thighs, shins and trunk."""
    neutral = rig.points(np.zeros((1, len(rig.names))))[0] / 100

    def lengths(body: Numbers) -> Numbers:
        trunk = np.linalg.norm(body[:, 5:7].mean(1) - body[:, 11:13].mean(1), axis=-1)
        bones = [np.linalg.norm(body[:, upper] - body[:, lower], axis=-1)
                 for upper, lower in ((11, 13), (12, 14), (13, 15), (14, 16))]
        return np.array([np.nanmedian(bone) for bone in [*bones, trunk]])
    ratios = lengths(points) / lengths(neutral[None])
    return float(np.clip(np.nanmedian(ratios), 0.9, 1.2))


def tidied(times: Numbers, points: Numbers) -> Numbers:
    """The points without the ends of limbs that have the wrong length, evened out over time."""
    kept = points.copy()
    for upper, lower in LIMBS:
        lengths = np.linalg.norm(points[:, upper] - points[:, lower], axis=1)
        wrong = np.abs(lengths / np.nanmedian(lengths) - 1) > WRONG_LENGTH
        for joint in ((lower, lower + 2) if lower in (15, 16) else (lower,)):
            kept[wrong, joint] = np.nan
    for joint in range(points.shape[1]):
        if np.isnan(kept[:, joint]).all():
            kept[:, joint] = points[:, joint]
    filled = fill_over_time(times, kept)
    away = np.abs(times[:, None] - times[None])
    share = np.exp(-(away / EVENING) ** 2 / 2)
    return np.einsum("ts,spa->tpa", share / share.sum(1, keepdims=True), filled)


def fit_views(views: list[ViewEvidence], times: Numbers, options: Options | None = None,
              rig: Rig | None = None, chain: Numbers | None = None) -> dict[str, Any]:
    """The whole fit; plain numbers out, ready for JSON.

    chain: the live chain's own 3D (instants, 19, 3), one more place to start from.
    """
    options, rig = options or Options(), rig or Rig()
    started = time.time()
    if len(views) < 2:
        raise ValueError("fewer than two views")
    exchanged, points = settle(views, times)
    fit = Fit(rig, views, times, options)
    guesses = {"settled": (points, exchanged)}
    for name, group in (("legs exchanged", "legs"), ("arms exchanged", "arms")):
        guesses[name] = (points[:, MIRRORED[group]],
                         [{one: which ^ (one == group) for one, which in view.items()}
                          for view in exchanged])
    if chain is not None:
        for name, body in (("chain", chain), ("chain, tidied", tidied(times, chain))):
            names = fit.choose_names(fill_over_time(times, body), np.zeros(len(views)))
            guesses[name] = (body, names)
    starts = {name: fit.improve(fit.start(*guess), FIRST_ROUNDS, WIDE)
              for name, guess in guesses.items()}
    finished = {}
    for name in sorted(starts, key=lambda name: starts[name].cost)[:STARTS_FINISHED]:
        fit.trust[:] = 1
        fit.weigh_views(starts[name])
        one = fit.improve(replace(starts[name], cost=np.inf), LAST_ROUNDS)
        finished[name] = (one, fit.trust.copy())
    fit.trust[:] = 1        # to compare them, every view counts alike
    first = min(finished, key=lambda name: fit.cost(finished[name][0]))
    state, fit.trust = finished[first]
    seconds = time.time() - started
    inside = rig.points(state.parameters)
    seen = fit.views_that_saw(state)
    size = state.parameters[0, rig.is_size]
    return dict(
        what="MHR rig fitted with Momentum", names=POINT_NAMES, times=times.tolist(),
        points=np.round(state.frames.to_world(inside), 4).tolist(),
        measured=np.pad(seen >= 2, ((0, 0), (0, 2))).tolist(),
        views_that_saw=seen.tolist(), start=first, kicking=fit.kicking_leg(state),
        cost_of_starts={name: round(other.cost, 1) for name, other in starts.items()},
        cost=round(state.cost, 1), size=round(state.frames.size, 4),
        sizes=dict(zip([name for name, is_size in zip(rig.names, rig.is_size) if is_size],
                       np.round(size, 4).tolist())),
        exchanged={str(view.shot): {group: view.offsets[which].tolist()
                                    for group, which in named.items()}
                   for view, named in zip(views, state.exchanged)},
        pictures={str(view.shot): len(view.times) for view in views},
        trust={str(view.shot): round(float(trust), 2) for view, trust in zip(views, fit.trust)},
        shifts={str(view.shot): round(float(shift), 3) for view, shift in zip(views, state.late)},
        pose=dict(parameter_names=rig.names, parameters=np.round(state.parameters, 5).tolist(),
                  turn=np.round(state.frames.turn, 6).tolist(),
                  middle=np.round(state.frames.middle, 5).tolist()),
        seconds=round(seconds, 2))


def fit_clip(given: list[dict[str, Any]], motion: dict[str, Any], options: Options | None = None,
             rig: Rig | None = None) -> dict[str, Any]:
    """`fit_views` of one finished run, as its motion.json has it."""
    if not motion.get("joints"):
        raise ValueError("the motion step refused: there is no window and no clock to fit to")
    times, chain = body_from_event(motion)
    return fit_views(views_from_motion(given, motion), times, options, rig, chain)


def read_run(path: Path) -> dict[str, Any]:
    """`given` and `motion` of a run: its folder, its motion.json, or its events file."""
    folder = path if path.is_dir() else path.parent
    choices = [folder / "motion.json", folder / "out/motion.json"]
    if path.suffix == ".json":
        choices = [path]
    for choice in choices:
        if choice.is_file():
            return json.loads(choice.read_text())
    raise FileNotFoundError("no motion.json in %s" % folder)


def main() -> None:
    """Fits one run and writes the answer. Exit 1 with {"refused": why} if there is none."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-sizes", action="store_true", help="one scale only")
    parser.add_argument("--no-smooth", action="store_true")
    parser.add_argument("--no-shift-clocks", action="store_true")
    arguments = parser.parse_args()
    run = read_run(arguments.run)
    options = Options(not arguments.no_sizes, not arguments.no_smooth,
                      not arguments.no_shift_clocks)
    try:
        answer = fit_clip(run["given"], run["motion"], options)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        answer = {"refused": str(error)}
    arguments.out.write_text(json.dumps(answer))
    if "refused" in answer:
        sys.exit("refused: " + answer["refused"])


if __name__ == "__main__":
    main()
