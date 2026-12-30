"""Three small blocks that let a Workflow Eval feed a Workflow made for batches of pictures.

build.py copies each run function, with the functions and constants it uses, into the definitions,
so any change to those changes the definitions. The hosted service runs them, supplies
`WorkflowImageData`, and passes the block itself as `self`.
"""

JPEG_BLOCK = 16      # pixels; build_cases.py fills each tile up to a multiple of this


def whole_jpeg_blocks(length: int) -> int:
    """A length in pixels, rounded up to a whole number of JPEG blocks."""
    blocks = (length + JPEG_BLOCK - 1) // JPEG_BLOCK
    return blocks * JPEG_BLOCK


def cut_tiles(
    film: "WorkflowImageData",
    tile_count: int,
    tile_width: int,
    tile_height: int,
) -> list["WorkflowImageData"]:
    """The first `tile_count` tiles of a large picture, left to right, then top to bottom.

    tile_width, tile_height: pixels of a tile without the filling, which is left out.
    Raises ValueError if the picture is not made of whole tiles or holds too few.
    """
    picture = film.numpy_image
    height, width = picture.shape[:2]
    cell_width = whole_jpeg_blocks(tile_width)
    cell_height = whole_jpeg_blocks(tile_height)
    columns, rows = width // cell_width, height // cell_height
    has_whole_tiles = columns >= 1 and width % cell_width == 0 and height % cell_height == 0
    if not has_whole_tiles or columns * rows < tile_count:
        raise ValueError("a film of %d x %d does not hold %d tiles of %d x %d"
                         % (width, height, tile_count, tile_width, tile_height))
    tiles = []
    for tile_index in range(tile_count):
        row, column = divmod(tile_index, columns)
        top, left = row * cell_height, column * cell_width
        tile = picture[top:top + tile_height, left:left + tile_width].copy()
        tiles.append(WorkflowImageData.copy_and_replace(origin_image_data=film, numpy_image=tile))
    return tiles


def run_cut(
    self: object,
    numbers: list[int],
    tile_width: int,
    tile_height: int,
    film: "WorkflowImageData",
    film_2: "WorkflowImageData | None" = None,
    film_3: "WorkflowImageData | None" = None,
    film_4: "WorkflowImageData | None" = None,
) -> list[dict[str, "WorkflowImageData"]]:
    """CutFilm: the frames on up to four large pictures, one for each of `numbers`, in order."""
    films = [picture for picture in (film, film_2, film_3, film_4) if picture is not None]
    # The frames lie as evenly on the pictures as `split_evenly` in build_cases.py spread them.
    starts = [round(len(numbers) * index / len(films)) for index in range(len(films) + 1)]
    frames = []
    for picture, start, end in zip(films, starts, starts[1:]):
        frames += cut_tiles(picture, end - start, int(tile_width), int(tile_height))
    return [{"frames": frame} for frame in frames]


def run_take(
        self: object, **films: list["WorkflowImageData"]) -> dict[str, "WorkflowImageData"]:
    """TakeFilm: each large picture out of its batch of one."""
    return {name: batch[0] for name, batch in films.items()}


def run_number(self: object, frame: int | None) -> dict[str, int]:
    """ContactNumber: the contact frame, or -1 if none was given."""
    return {"contact_frame": -1 if frame is None else int(frame)}
