"""The generic baseline: CLIP's embedding of the player's crop, asked of Roboflow.

From the project root, after build_pictures.py:
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/embeddings/pose/embed_crops.py

Writes out/clip.npz: one embedding (512 numbers) under each picture's name. What is stored is not
asked for again.
"""
import sys

import cv2
import numpy as np
from numpy.typing import NDArray

import build_pictures
from build_pictures import OUT, ROOT, Picture

sys.path.insert(0, str(ROOT / "pipeline/workflows_hosted"))
import hosted  # noqa: E402

CLIP_FILE = OUT / "clip.npz"
# The definition of the earlier test; hosted.run looks for it from its own folder.
DEFINITION = "../../experiments/embeddings/failures/clip"
CROP_SIZE = 224                 # pixels; what ViT-B-32 looks at
CROP_MARGIN = 0.15              # room round the joints, as a share of the longer side
PICTURES_PER_REQUEST = 16       # keeps the whole job under the 60 calls it was allowed

Embedding = NDArray[np.float32]     # shape (512,)


def main() -> None:
    """Embed every picture that is not stored yet, and store after each request."""
    embeddings = load_embeddings()
    pictures = build_pictures.load_pictures()
    missing = [picture for picture in pictures if picture.name not in embeddings]
    for start in range(0, len(missing), PICTURES_PER_REQUEST):
        batch = missing[start:start + PICTURES_PER_REQUEST]
        embeddings.update(ask_for_embeddings(batch))
        np.savez(CLIP_FILE, **embeddings)
    print(f"{len(embeddings)} embeddings stored, {len(hosted.calls)} hosted calls made")


def load_embeddings() -> dict[str, Embedding]:
    """{picture name: embedding}; empty before the first request."""
    if not CLIP_FILE.is_file():
        return {}
    with np.load(CLIP_FILE) as stored:
        return dict(stored)


def ask_for_embeddings(pictures: list[Picture]) -> dict[str, Embedding]:
    """One hosted request. Raises RuntimeError if the service refuses it."""
    crops = [hosted.image(cv2.imencode(".jpg", player_crop(picture))[1].tobytes())
             for picture in pictures]
    rows, _ = hosted.run(DEFINITION, {"image": crops})
    return {picture.name: np.array(row["embedding"], np.float32)
            for picture, row in zip(pictures, rows, strict=True)}


def player_crop(picture: Picture) -> NDArray[np.uint8]:
    """The square round his known joints, CROP_SIZE wide; black where the picture ends."""
    image = cv2.imread(str(ROOT / picture.path))
    joints = np.array(picture.joints)
    smallest, largest = np.nanmin(joints, axis=0), np.nanmax(joints, axis=0)
    side = (largest - smallest).max() * (1 + 2 * CROP_MARGIN)
    left, top = (smallest + largest) / 2 - side / 2
    zoom = CROP_SIZE / side
    move_and_zoom = np.array([[zoom, 0, -left * zoom], [0, zoom, -top * zoom]])
    return cv2.warpAffine(image, move_and_zoom, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_AREA)


if __name__ == "__main__":
    main()
