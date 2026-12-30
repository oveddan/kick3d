"""The distance between every two pictures, in each of the embeddings that are compared."""
import numpy as np

import embed_crops
from build_pictures import TRAINING, Picture
from descriptors import Descriptor, Distances, describe, mirrored, pose_distances, view_distances

POSE = "pose"
POSE_MIRROR = "pose, mirror image counts as equal"
VIEW = "view"
COMBINED = "pose + view"
COMBINED_MIRROR = "pose + view, mirror image counts as equal"
GENERIC = "CLIP on the crop"


def all_distances(pictures: list[Picture]) -> dict[str, Distances]:
    """{embedding: distances}, each of shape (pictures, pictures), in the pictures' order."""
    return joint_distances(pictures) | {GENERIC: generic_distances(pictures)}


def joint_distances(pictures: list[Picture]) -> dict[str, Distances]:
    """The embeddings that need only the 2D joints."""
    here = [describe(np.array(picture.joints), picture.scale) for picture in pictures]
    in_mirror = [mirrored(descriptor) for descriptor in here]
    pose_unit, view_unit = units_of_training(here, pictures)
    pose, view = pose_distances(here, here), view_distances(here, here)
    pose_to_mirror = pose_distances(here, in_mirror)
    view_to_mirror = view_distances(here, in_mirror)
    combined = combine(pose / pose_unit, view / view_unit)
    combined_to_mirror = combine(pose_to_mirror / pose_unit, view_to_mirror / view_unit)
    return {
        POSE: pose,
        POSE_MIRROR: np.fmin(pose, pose_to_mirror),
        VIEW: view,
        COMBINED: combined,
        COMBINED_MIRROR: np.fmin(combined, combined_to_mirror),
    }


def units_of_training(descriptors: list[Descriptor],
                      pictures: list[Picture]) -> tuple[float, float]:
    """The middle distance between two training pictures, in pose (metres) and in view."""
    training = [descriptor for descriptor, picture in zip(descriptors, pictures)
                if picture.group == TRAINING]
    pairs = np.triu_indices(len(training), k=1)     # each pair once, no picture with itself
    pose_unit = np.nanmedian(pose_distances(training, training)[pairs])
    view_unit = np.nanmedian(view_distances(training, training)[pairs])
    return float(pose_unit), float(view_unit)


def combine(pose: Distances, view: Distances) -> Distances:
    """Root mean square of the two parts, equal weights, each already in its own unit."""
    return np.sqrt((pose ** 2 + view ** 2) / 2)


def generic_distances(pictures: list[Picture]) -> Distances:
    """1 minus the cosine between the CLIP embeddings of the crops."""
    stored = embed_crops.load_embeddings()
    vectors = np.array([stored[picture.name] for picture in pictures], float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return 1 - vectors @ vectors.T
