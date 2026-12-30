"""Do the shots where the camera is refused look alike? Clusters, and guesses scored by clip.

Runs offline on what embed_shots.py stored in out/, from the project root:
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/failures/analyse.py clip perception_encoder

Prints the tables of README.md for each model named. Writes:
    scatter.png                     every shot's middle frame in two dimensions, without footage
    out/cluster_<model>_<n>.jpg     the middle frames of each cluster (footage, not in git)

A guess about a shot is always made from the other six clips only: shots of one clip share a
stadium, kits and a broadcaster, so a neighbour from the same clip would give the answer away.
"""
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage

import embed_shots
from embed_shots import CONTACT, HERE, MIDDLE, NOT_TRIED, OUT, REFUSED, SOLVED, Shot

matplotlib.use("Agg")       # draws to a file, without a window
import matplotlib.pyplot as plt  # noqa: E402

# ---- the guesses; both settings were chosen by hand before any score was seen, and not tuned
NEIGHBOURS = 5              # odd, so that a vote cannot end level
RIDGE_PENALTY = 1.0         # holds the linear weights small: there are far more numbers than shots
SHUFFLES = 1000             # of the labels, to see what score chance alone reaches
RANDOM_SEED = 0

# ---- the clusters
CLUSTER_COUNT = 6           # "a handful", chosen by hand

# ---- the contact sheet of a cluster, pixels
TILE_SIZE = (320, 180)      # width, height
TILES_ACROSS = 6
LABEL_POSITION = (6, 20)
LABEL_COLOUR = (0, 255, 255)        # yellow, as blue-green-red
LABEL_SCALE = 0.5

# ---- the scatter plot
MARKER_OF_CLIP = dict(zip(embed_shots.clips.NAME, "osD^vPX"))
COLOUR_OF_CAMERA = {SOLVED: "#2a78d6", REFUSED: "#eb6834", NOT_TRIED: "#c3c2b7"}
SURFACE_COLOUR = "#fcfcfb"
TEXT_COLOUR = "#52514e"
FIGURE_SIZE = (12, 6.6)     # inches
MARKER_AREA = 75            # square points

Vectors = NDArray[np.float64]       # shape (shots, length); every row has length 1
Answers = NDArray[np.bool_]         # shape (shots,): the yes or no that is guessed, or the guess
Guesser = Callable[[Vectors, Answers, Vectors], Answers]    # (known, their answers, asked)


def main() -> None:
    """Print the tables for each model on the command line and draw the pictures."""
    models = sys.argv[1:]
    shots: list[Shot] = json.loads(embed_shots.SHOTS_FILE.read_text())
    print_label_counts(shots)
    for model in models:
        print(f"\n## {model}")
        print_guesses(model, shots)
        report_clusters(model, shots)
    draw_scatter(models, shots)


def unit_vectors(model: str, shots: list[Shot], moment: str) -> Vectors:
    """The shots' embeddings at one moment, made length 1: their products are cosines."""
    embeddings = embed_shots.load_embeddings(model)
    rows = [embeddings[embed_shots.picture_name(shot, moment)] for shot in shots]
    vectors = np.array(rows, np.float64)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def print_label_counts(shots: list[Shot]) -> None:
    """A row a clip: shots, kick shots, and the camera verdicts of the kick shots."""
    print("| Clip | shots | kick shots | camera solved | refused | not tried (no contact) |")
    print("|---|---|---|---|---|---|")
    for clip in embed_shots.clips.NAME:
        of_clip = [shot for shot in shots if shot["clip"] == clip]
        verdicts = Counter(shot["camera"] for shot in of_clip if shot["is_kick_shot"])
        kick_shots = verdicts.total()
        print(f"| {clip} | {len(of_clip)} | {kick_shots} | {verdicts[SOLVED]} "
              f"| {verdicts[REFUSED]} | {verdicts[NOT_TRIED]} |")


# ---- guessing a label from the other clips
def print_guesses(model: str, shots: list[Shot]) -> None:
    """The three questions: camera refused, from either moment, and whether it is a kick shot."""
    tried = [shot for shot in shots if shot["camera"] != NOT_TRIED]
    is_refused = np.array([shot["camera"] == REFUSED for shot in tried])
    is_kick_shot = np.array([shot["is_kick_shot"] for shot in shots])
    for moment in (MIDDLE, CONTACT):
        vectors = unit_vectors(model, tried, moment)
        print_question(f"camera refused, from the {moment} frame", vectors, is_refused, tried)
    print_question("is a kick shot, from the middle frame",
                   unit_vectors(model, shots, MIDDLE), is_kick_shot, shots)


def print_question(question: str, vectors: Vectors, answers: Answers, shots: list[Shot]) -> None:
    """Right guesses per clip left out, beside always giving the commoner answer of all clips."""
    clip_of_shot = np.array([shot["clip"] for shot in shots])
    commoner_answer = answers.mean() > 1 / 2
    by_neighbours = guess_each_clip(guess_by_neighbours, vectors, answers, clip_of_shot)
    by_line = guess_each_clip(guess_by_line, vectors, answers, clip_of_shot)
    columns = [answers == commoner_answer, by_neighbours == answers, by_line == answers]
    print(f"\n{question}: shots guessed right\n")
    print("| Clip left out | shots | always the commoner answer | neighbours | linear |")
    print("|---|---|---|---|---|")
    for clip in embed_shots.clips.NAME:
        in_clip = clip_of_shot == clip
        print_row(clip, [column[in_clip] for column in columns])
    print_row("all", columns)
    ways = (("neighbours", guess_by_neighbours, by_neighbours), ("linear", guess_by_line, by_line))
    for name, guesser, guesses in ways:
        share = share_reached_by_chance(guesser, vectors, answers, clip_of_shot)
        print(f"{name}: says yes to {guesses[answers].sum()} of the {answers.sum()} yes shots "
              f"and to {guesses[~answers].sum()} of the {(~answers).sum()} no shots; "
              f"shuffled labels do as well in {share:.1%} of {SHUFFLES} tries")


def print_row(name: str, columns: list[Answers]) -> None:
    """One table row: the number of shots, then how many each way got right, with its share."""
    cells = [f"{column.sum()} ({column.mean():.0%})" for column in columns]
    print(f"| {name} | {len(columns[0])} | {' | '.join(cells)} |")


def guess_each_clip(guesser: Guesser, vectors: Vectors, answers: Answers,
                    clip_of_shot: NDArray[np.str_]) -> Answers:
    """A guess for every shot, each made from the shots of the other clips only."""
    guesses = np.zeros_like(answers)
    for clip in np.unique(clip_of_shot):
        left_out = clip_of_shot == clip
        guesses[left_out] = guesser(vectors[~left_out], answers[~left_out], vectors[left_out])
    return guesses


def guess_by_neighbours(known: Vectors, answers: Answers, asked: Vectors) -> Answers:
    """The majority among the NEIGHBOURS known shots with the highest cosine similarity."""
    similarities = asked @ known.T
    nearest = np.argsort(-similarities, axis=1)[:, :NEIGHBOURS]
    return answers[nearest].mean(axis=1) > 1 / 2


def guess_by_line(known: Vectors, answers: Answers, asked: Vectors) -> Answers:
    """A linear classifier: ridge regression on yes = 1 and no = -1, cut at 0."""
    targets = np.where(answers, 1.0, -1.0)
    centre = known.mean(axis=0)
    centred = known - centre
    # Solved between shots, not between embedding numbers: the same answer from a smaller system.
    products = centred @ centred.T + RIDGE_PENALTY * np.eye(len(known))
    weights = centred.T @ np.linalg.solve(products, targets - targets.mean())
    return (asked - centre) @ weights + targets.mean() > 0


def share_reached_by_chance(guesser: Guesser, vectors: Vectors, answers: Answers,
                            clip_of_shot: NDArray[np.str_]) -> float:
    """How often labels shuffled within each clip are guessed at least as well as the real ones.

    Within a clip, so that every clip keeps its own share of yes and no.
    """
    random = np.random.default_rng(RANDOM_SEED)
    right = (guess_each_clip(guesser, vectors, answers, clip_of_shot) == answers).sum()
    as_good = 0
    for _ in range(SHUFFLES):
        shuffled = answers.copy()
        for clip in np.unique(clip_of_shot):
            in_clip = clip_of_shot == clip
            shuffled[in_clip] = random.permutation(answers[in_clip])
        guesses = guess_each_clip(guesser, vectors, shuffled, clip_of_shot)
        as_good += (guesses == shuffled).sum() >= right
    return as_good / SHUFFLES


# ---- clusters
def report_clusters(model: str, shots: list[Shot]) -> None:
    """Cluster the middle frames of all shots, print each cluster's make-up, draw its sheet."""
    vectors = unit_vectors(model, shots, MIDDLE)
    cluster_of_shot = fcluster(linkage(vectors, "ward"), CLUSTER_COUNT, "maxclust")
    print("\n| Cluster | shots | solved | refused | not tried | not a kick shot | per clip |")
    print("|---|---|---|---|---|---|---|")
    for cluster in range(1, CLUSTER_COUNT + 1):
        members = [shot for shot, its in zip(shots, cluster_of_shot) if its == cluster]
        print_cluster(cluster, members)
        draw_sheet(OUT / f"cluster_{model}_{cluster}.jpg", members)
    print(f"most similar other shot is from the same clip: {same_clip_share(vectors, shots):.0%}")


def print_cluster(cluster: int, members: list[Shot]) -> None:
    """One table row."""
    verdicts = Counter(shot["camera"] for shot in members if shot["is_kick_shot"])
    others = len(members) - verdicts.total()
    clips = Counter(shot["clip"] for shot in members)
    clip_counts = ", ".join(f"{clip} {count}" for clip, count in clips.items())
    print(f"| {cluster} | {len(members)} | {verdicts[SOLVED]} | {verdicts[REFUSED]} "
          f"| {verdicts[NOT_TRIED]} | {others} | {clip_counts} |")


def same_clip_share(vectors: Vectors, shots: list[Shot]) -> float:
    """The share of shots whose nearest other shot belongs to their own clip."""
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)     # a shot is not its own neighbour
    nearest = similarities.argmax(axis=1)
    same = [shot["clip"] == shots[index]["clip"] for shot, index in zip(shots, nearest)]
    return float(np.mean(same))


def draw_sheet(path: Path, members: list[Shot]) -> None:
    """Write one picture with the labelled middle frames of a cluster."""
    tiles = [labelled_tile(shot) for shot in members]
    spare_places = -len(tiles) % TILES_ACROSS
    tiles += [np.zeros_like(tiles[0])] * spare_places
    rows = [np.hstack(tiles[start:start + TILES_ACROSS])
            for start in range(0, len(tiles), TILES_ACROSS)]
    cv2.imwrite(str(path), np.vstack(rows))


def labelled_tile(shot: Shot) -> NDArray[np.uint8]:
    """The shot's middle frame at TILE_SIZE, with its clip, number and camera verdict on it."""
    picture = cv2.imread(str(embed_shots.picture_path(embed_shots.picture_name(shot, MIDDLE))))
    tile = cv2.resize(picture, TILE_SIZE, interpolation=cv2.INTER_AREA)
    verdict = shot["camera"] if shot["is_kick_shot"] else "not a kick"
    label = f"{shot['clip']} {shot['shot']}: {verdict}"
    cv2.putText(tile, label, LABEL_POSITION, cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE, LABEL_COLOUR)
    return tile


# ---- the scatter plot
def draw_scatter(models: list[str], shots: list[Shot]) -> None:
    """scatter.png: a panel a model; colour is the camera verdict, shape is the clip."""
    figure, panels = plt.subplots(1, len(models), figsize=FIGURE_SIZE, squeeze=False,
                                  facecolor=SURFACE_COLOUR)
    for panel, model in zip(panels[0], models):
        draw_panel(panel, model, shots)
    figure.legend(handles=legend_marks(), loc="lower center", ncols=5, frameon=False,
                  labelcolor=TEXT_COLOUR)
    figure.suptitle("Middle frame of every shot, by appearance", color=TEXT_COLOUR)
    figure.tight_layout(rect=(0, 0.1, 1, 1))        # the lowest tenth is the legend's
    figure.savefig(HERE / "scatter.png", dpi=150)


def draw_panel(panel: plt.Axes, model: str, shots: list[Shot]) -> None:
    """One model's shots on the two directions in which they differ most."""
    positions, shares = two_dimensions(unit_vectors(model, shots, MIDDLE))
    # Grey first, so that the shots with a verdict lie on top.
    order = sorted(range(len(shots)), key=lambda index: shots[index]["camera"] != NOT_TRIED)
    for index in order:
        shot = shots[index]
        panel.scatter(*positions[index], s=MARKER_AREA, marker=MARKER_OF_CLIP[shot["clip"]],
                      color=COLOUR_OF_CAMERA[shot["camera"]], edgecolors=SURFACE_COLOUR)
    panel.set_title(model.replace("_", " "), color=TEXT_COLOUR)
    panel.set_xlabel(f"first component ({shares[0]:.0%} of the variance)", color=TEXT_COLOUR)
    panel.set_ylabel(f"second component ({shares[1]:.0%})", color=TEXT_COLOUR)
    panel.set_facecolor(SURFACE_COLOUR)
    panel.set_xticks([])
    panel.set_yticks([])


def two_dimensions(vectors: Vectors) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Principal components: (positions, a row of two a shot; share of variance of each)."""
    left, strengths, _ = np.linalg.svd(vectors - vectors.mean(axis=0), full_matrices=False)
    shares = strengths ** 2 / (strengths ** 2).sum()
    return left[:, :2] * strengths[:2], shares[:2]


def legend_marks() -> list[plt.Line2D]:
    """A mark for each colour, then one for each shape."""
    names = {SOLVED: "camera solved", REFUSED: "camera refused",
             NOT_TRIED: "camera not tried (no contact, or not a kick shot)"}
    colours = [plt.Line2D([], [], linestyle="", marker="o", color=colour, label=names[verdict])
               for verdict, colour in COLOUR_OF_CAMERA.items()]
    shapes = [plt.Line2D([], [], linestyle="", marker=marker, color=TEXT_COLOUR, label=clip)
              for clip, marker in MARKER_OF_CLIP.items()]
    return colours + shapes


if __name__ == "__main__":
    main()
