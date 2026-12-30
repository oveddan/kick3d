"""Three questions about each embedding, answered as the tables of README.md.

    pipeline/workflow/.venv/bin/python -B experiments/embeddings/pose/measure.py

A. Does it group by pose and view, or by clip (kit, stadium, broadcaster)?
B. How far from the training pictures is each held-out set?
C. Does that distance predict how badly the fine-tuned model does?

Runs offline on what build_pictures.py and embed_crops.py stored. Writes a contact sheet of each
cluster to out/clusters/ (footage, not in git).
"""
from collections import Counter
from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

import build_pictures
from build_pictures import (HAND_MARKED, MOTION, OUT, PULISIC_FRONT, RONALDO_TEST, TRAINING,
                            VALIDATION, YAMAL, Picture)
from descriptors import Distances
from embed_crops import CROP_SIZE, player_crop
from embeddings import COMBINED_MIRROR, GENERIC, POSE, VIEW, all_distances

CLUSTER_COUNT = 10              # chosen by hand: a few more than the seven clips
CLUSTER_SHEETS = OUT / "clusters"
EMBEDDINGS_DRAWN = [POSE, VIEW, COMBINED_MIRROR, GENERIC]
TILES_ACROSS = 8
MOST_TILES = 32                 # on one sheet, spread evenly over the cluster

# Uncertainty: whole stretches of film are drawn again, since neighbouring frames are near copies.
RESAMPLES = 2000
STRETCH = 10                    # frames
INTERVAL = (5, 95)              # percentiles: a 90 % interval
RANDOM_SEED = 0

# Held-out sets that also have the stock model's miss: the fair comparison of the two.
HELD_OUT_WITH_STOCK = [HAND_MARKED, PULISIC_FRONT, YAMAL]
# Pictures of other kicks that no weight was learned from: a stand-in training set.
NEVER_TRAINED = [RONALDO_TEST, VALIDATION]

Indices = NDArray[np.int64]         # positions in the list of all pictures
Values = NDArray[np.float64]        # one number a picture


def main() -> None:
    """Print the three tables."""
    pictures = build_pictures.load_pictures()
    distances = all_distances(pictures)
    print_grouping(pictures, distances)
    print_coverage(pictures, distances)
    print_prediction(pictures, distances)
    print_is_it_our_training(pictures, distances)
    for name in EMBEDDINGS_DRAWN:
        draw_clusters(name, pictures, distances[name])


def positions(pictures: list[Picture], group: str, clip: str | None = None) -> Indices:
    """Where a group's pictures are in the list; of one clip only, if given."""
    return np.array([number for number, picture in enumerate(pictures)
                     if picture.group == group and clip in (None, picture.clip)])


# ---- A: grouped by what?
def print_grouping(pictures: list[Picture], distances: dict[str, Distances]) -> None:
    """A row an embedding: how much its neighbourhoods follow the clip, and the viewing angle."""
    print("\n## A\n| Embedding | commonest clip's share of a cluster (chance) "
          "| nearest picture of another shot is of the same clip (chance) "
          "| turn between him and his nearest of another clip, degrees (any other clip's) |")
    print("|---|---|---|---|")
    # The motion and hand-marked frames repeat views that the other groups already hold.
    members = np.array([number for number, picture in enumerate(pictures)
                        if picture.group not in (MOTION, HAND_MARKED)])
    for name, table in distances.items():
        clips = np.array([pictures[number].clip for number in members])
        clusters = clusters_of(table[np.ix_(members, members)])
        share, chance_share = commonest_clip_share(clusters, clips)
        same_clip, same_clip_chance = same_clip_neighbours(pictures, members, table)
        turn, any_turn = turn_to_nearest(pictures, table)
        print(f"| {name} | {share:.0%} ({chance_share:.0%}) "
              f"| {same_clip:.0%} ({same_clip_chance:.0%}) | {turn:.0f} ({any_turn:.0f}) |")


def clusters_of(table: Distances) -> Indices:
    """A cluster number a picture. Pairs that cannot be compared count as the farthest pair."""
    filled = np.where(np.isfinite(table), table, np.nanmax(table))
    np.fill_diagonal(filled, 0)
    condensed = squareform(filled, checks=False)
    # Ward's rule gives clusters of like size; "average" put nearly all pictures into one.
    return fcluster(linkage(condensed, "ward"), CLUSTER_COUNT, "maxclust")


def commonest_clip_share(clusters: Indices, clips: NDArray[np.str_]) -> tuple[float, float]:
    """The share of pictures that are of their cluster's commonest clip; the same by chance."""
    generator = np.random.default_rng(RANDOM_SEED)

    def share(labels: NDArray[np.str_]) -> float:
        commonest = [Counter(labels[clusters == cluster]).most_common(1)[0][1]
                     for cluster in np.unique(clusters)]
        return sum(commonest) / len(labels)

    by_chance = [share(generator.permutation(clips)) for _ in range(100)]
    return share(clips), float(np.mean(by_chance))


def same_clip_neighbours(pictures: list[Picture], members: Indices,
                         table: Distances) -> tuple[float, float]:
    """How often the nearest picture of another shot is of the same clip; the same by chance.

    Pictures of the same shot are left out: neighbouring frames are alike in every embedding.
    """
    clips = np.array([pictures[number].clip for number in members])
    shots = np.array([f"{pictures[number].clip} {pictures[number].shot}" for number in members])
    hits, chances = [], []
    for row, number in enumerate(members):
        is_other_shot = shots != shots[row]
        to_others = np.where(is_other_shot, table[number, members], np.nan)
        hits.append(clips[np.nanargmin(to_others)] == clips[row])
        chances.append((clips[is_other_shot] == clips[row]).mean())
    return float(np.mean(hits)), float(np.mean(chances))


def turn_to_nearest(pictures: list[Picture], table: Distances) -> tuple[float, float]:
    """Middle angle, degrees, between the solved views of a picture and its nearest of other clips.

    Second value: the same against all pictures of other clips. The solved view comes from the 3D
    body and the camera, so it is a check that no embedding has seen.
    """
    solved = np.array([number for number, picture in enumerate(pictures) if picture.solved_view])
    clips = np.array([pictures[number].clip for number in solved])
    views = np.array([pictures[number].solved_view for number in solved])
    turns = np.degrees(np.arccos(np.clip(views @ views.T, -1, 1)))
    is_other_clip = clips[:, None] != clips[None]
    to_others = np.where(is_other_clip, table[np.ix_(solved, solved)], np.nan)
    nearest = np.nanargmin(to_others, axis=1)
    return (float(np.median(turns[np.arange(len(solved)), nearest])),
            float(np.median(turns[is_other_clip])))


# ---- B: how well covered?
def print_coverage(pictures: list[Picture], distances: dict[str, Distances]) -> None:
    """A row a set: the middle distance to the nearest training picture.

    Distances are divided by what a training kick has to the four other training kicks, so 1.0
    means "as far as a kick that was never seen usually is".
    """
    print("\n## B\n| Set | pictures | " + " | ".join(distances) + " |")
    print("|---|---|" + "---|" * len(distances))
    training = positions(pictures, TRAINING)
    training_clips = np.array([pictures[number].clip for number in training])
    left_out = {name: nearest_in_other_clips(table[np.ix_(training, training)], training_clips)
                for name, table in distances.items()}
    units = {name: np.nanmedian(values) for name, values in left_out.items()}
    for clip in dict.fromkeys(training_clips):
        is_clip = training_clips == clip
        cells = [np.nanmedian(left_out[name][is_clip]) / units[name] for name in distances]
        print_cells(f"{clip}, left out of training", is_clip.sum(), cells)
    for group in (YAMAL, PULISIC_FRONT, HAND_MARKED, RONALDO_TEST, VALIDATION):
        members = positions(pictures, group)
        cells = [np.nanmedian(nearest_training(table, members, training)) / units[name]
                 for name, table in distances.items()]
        print_cells(group, len(members), cells)
    print("1.0 is: " + ", ".join(f"{name} {unit:.2f}" for name, unit in units.items()))


def nearest_in_other_clips(table: Distances, clips: NDArray[np.str_]) -> Values:
    """For each picture the distance to the nearest one of another clip."""
    is_other_clip = clips[:, None] != clips[None]
    return np.nanmin(np.where(is_other_clip, table, np.nan), axis=1)


def nearest_training(table: Distances, members: Indices, training: Indices) -> Values:
    """For each of the members the distance to its nearest training picture."""
    return np.nanmin(table[np.ix_(members, training)], axis=1)


def print_cells(title: str, count: int, cells: list[float]) -> None:
    """One table row with two decimals."""
    print(f"| {title} | {count} | " + " | ".join(f"{cell:.2f}" for cell in cells) + " |")


# ---- C: does distance predict the miss?
def print_prediction(pictures: list[Picture], distances: dict[str, Distances]) -> None:
    """For each embedding a table with a row a set, then the held-out sets taken together."""
    training = positions(pictures, TRAINING)
    motion_clips = dict.fromkeys(picture.clip for picture in pictures if picture.group == MOTION)
    sets = {group: positions(pictures, group) for group in HELD_OUT_WITH_STOCK}
    sets |= {f"{MOTION}, {clip}": positions(pictures, MOTION, clip) for clip in motion_clips}
    fine_tuned = misses(pictures, "fine_tuned_miss")
    stock = misses(pictures, "stock_miss")
    stretches = stretches_of(pictures)
    for name, table in distances.items():
        print(f"\n## C, {name}\n| Set | pictures | fine-tuned: rank correlation (90 %) "
              "| nearest third, farthest third, % | stock: rank correlation (90 %) "
              "| nearest, farthest third, % |\n|---|---|---|---|---|---|")
        nearest = np.nanmin(table[:, training], axis=1)
        for title, members in sets.items():
            print_prediction_row(title, [members], nearest, fine_tuned, stock, stretches)
        together = [sets[group] for group in HELD_OUT_WITH_STOCK]
        print_prediction_row("**the three with stock, ranked within each**", together, nearest,
                             fine_tuned, stock, stretches)
        all_motion = [sets[f"{MOTION}, {clip}"] for clip in motion_clips]
        print_prediction_row("**all motion frames, ranked within each clip**", all_motion,
                             nearest, fine_tuned, stock, stretches)


def print_is_it_our_training(pictures: list[Picture], distances: dict[str, Distances]) -> None:
    """Is a far picture hard because we lack such pictures, or because it is hard for any model?

    Two checks on the held-out sets with both misses. The second column measures distance to
    pictures no training saw instead: if that predicts as well, distance only says "a strange
    pose". The third holds the stock model's miss equal: what is left cannot be general hardness,
    as far as one model's miss measures that.
    """
    print("\n## C, is it our training set?\n| Embedding | fine-tuned miss and distance to "
          "training | ... to pictures never trained on | ... to training, stock miss held equal "
          "(90 %) |\n|---|---|---|---|")
    training = positions(pictures, TRAINING)
    never_trained = np.concatenate([positions(pictures, group) for group in NEVER_TRAINED])
    sets = [positions(pictures, group) for group in HELD_OUT_WITH_STOCK]
    fine_tuned = misses(pictures, "fine_tuned_miss")
    stock = misses(pictures, "stock_miss")
    stretches = stretches_of(pictures)
    for name, table in distances.items():
        nearest = np.nanmin(table[:, training], axis=1)
        to_others = np.nanmin(table[:, never_trained], axis=1)

        def left_over(drawn: list[Indices], nearest: Values = nearest) -> float:
            return correlation_beyond(drawn, nearest, fine_tuned, stock)

        low, high = resampled_interval(sets, left_over, stretches)
        print(f"| {name} | {rank_correlation(sets, nearest, fine_tuned):+.2f} "
              f"| {rank_correlation(sets, to_others, fine_tuned):+.2f} "
              f"| {left_over(sets):+.2f} ({low:+.2f} to {high:+.2f}) |")


def correlation_beyond(sets: list[Indices], nearest: Values, values: Values,
                       held_equal: Values) -> float:
    """The partial rank correlation of nearest and values, with held_equal taken out of both."""
    direct = rank_correlation(sets, nearest, values)
    with_nearest = rank_correlation(sets, nearest, held_equal)
    with_values = rank_correlation(sets, values, held_equal)
    left_over = np.sqrt((1 - with_nearest ** 2) * (1 - with_values ** 2))
    return (direct - with_nearest * with_values) / left_over


def stretches_of(pictures: list[Picture]) -> NDArray[np.str_]:
    """The name of the STRETCH of film each picture is from."""
    return np.array([f"{picture.clip} {picture.frame // STRETCH}" for picture in pictures])


def misses(pictures: list[Picture], field: str) -> Values:
    """One of the two misses of every picture, NaN where none is stored."""
    return np.array([getattr(picture, field) for picture in pictures], float)


def print_prediction_row(title: str, sets: list[Indices], nearest: Values, fine_tuned: Values,
                         stock: Values, stretches: NDArray[np.str_]) -> None:
    """One row: both models on the same pictures."""
    count = sum(len(members) for members in sets)
    cells = [cell for values in (fine_tuned, stock)
             for cell in prediction_cells(sets, nearest, values, stretches)]
    print(f"| {title} | {count} | " + " | ".join(cells) + " |")


def prediction_cells(sets: list[Indices], nearest: Values, values: Values,
                     stretches: NDArray[np.str_]) -> tuple[str, str]:
    """The correlation with its interval, and the mean miss of the two outer thirds."""
    known = [members[np.isfinite(values[members])] for members in sets]
    if not all(len(members) for members in known):
        return "", ""
    correlation = rank_correlation(known, nearest, values)

    def correlate(drawn: list[Indices]) -> float:
        return rank_correlation(drawn, nearest, values)

    low, high = resampled_interval(known, correlate, stretches)
    near_miss, far_miss = outer_thirds(known, nearest, values)
    return f"{correlation:+.2f} ({low:+.2f} to {high:+.2f})", f"{near_miss:.1f}, {far_miss:.1f}"


def rank_correlation(sets: list[Indices], nearest: Values, values: Values) -> float:
    """Spearman's correlation; with several sets, ranks are taken within each set.

    So one set being both farther away and harder than another does not count as prediction.
    """
    distance_ranks = np.concatenate([centred_ranks(nearest[members]) for members in sets])
    miss_ranks = np.concatenate([centred_ranks(values[members]) for members in sets])
    lengths = np.linalg.norm(distance_ranks) * np.linalg.norm(miss_ranks)
    return float(distance_ranks @ miss_ranks / lengths) if lengths else np.nan


def centred_ranks(values: Values) -> Values:
    """Ranks from -1/2 to 1/2, whatever the size of the set."""
    ranks = rankdata(values) / len(values)
    return ranks - ranks.mean()


def resampled_interval(sets: list[Indices], correlate: Callable[[list[Indices]], float],
                       stretches: NDArray[np.str_]) -> tuple[float, float]:
    """The INTERVAL of the correlation when whole stretches of film are drawn again."""
    generator = np.random.default_rng(RANDOM_SEED)
    pieces_of_sets = [pieces_of(members, stretches) for members in sets]

    def draw_again(pieces: list[Indices]) -> Indices:
        chosen = generator.integers(len(pieces), size=len(pieces))
        return np.concatenate([pieces[number] for number in chosen])

    correlations = [
        correlate([draw_again(pieces) for pieces in pieces_of_sets])
        for _ in range(RESAMPLES)
    ]
    low, high = np.nanpercentile(correlations, INTERVAL)
    return float(low), float(high)


def pieces_of(members: Indices, stretches: NDArray[np.str_]) -> list[Indices]:
    """The members, split by the stretch of film they are from."""
    return [members[stretches[members] == stretch] for stretch in np.unique(stretches[members])]


def outer_thirds(sets: list[Indices], nearest: Values, values: Values) -> tuple[float, float]:
    """Mean miss of the third nearest to training and of the farthest, thirds of each set."""
    near, far = [], []
    for members in sets:
        in_order = members[np.argsort(nearest[members])]
        third = max(1, len(members) // 3)
        near.extend(values[in_order[:third]])
        far.extend(values[in_order[-third:]])
    return float(np.mean(near)), float(np.mean(far))


# ---- contact sheets
def draw_clusters(name: str, pictures: list[Picture], table: Distances) -> None:
    """One sheet a cluster, and its make-up in print."""
    CLUSTER_SHEETS.mkdir(exist_ok=True)
    members = np.array([number for number, picture in enumerate(pictures)
                        if picture.group not in (MOTION, HAND_MARKED)])
    clusters = clusters_of(table[np.ix_(members, members)])
    print(f"\nClusters, {name}")
    for cluster in np.unique(clusters):
        inside = [pictures[number] for number in members[clusters == cluster]]
        make_up = Counter(picture.clip for picture in inside).most_common()
        print(f"{cluster}: {len(inside)} pictures, "
              + ", ".join(f"{clip} {count}" for clip, count in make_up))
        file_name = f"{name.replace(' ', '_')}_{cluster}.jpg"
        cv2.imwrite(str(CLUSTER_SHEETS / file_name), sheet_of(inside))


def sheet_of(pictures: list[Picture]) -> NDArray[np.uint8]:
    """The players' crops side by side; at most MOST_TILES, spread evenly over the list."""
    chosen = np.linspace(0, len(pictures) - 1, min(MOST_TILES, len(pictures))).astype(int)
    tiles = [player_crop(pictures[number]) for number in chosen]
    spare_places = -len(tiles) % TILES_ACROSS
    tiles += [np.zeros((CROP_SIZE, CROP_SIZE, 3), np.uint8)] * spare_places
    rows = [np.hstack(tiles[start:start + TILES_ACROSS])
            for start in range(0, len(tiles), TILES_ACROSS)]
    return np.vstack(rows)


if __name__ == "__main__":
    main()
