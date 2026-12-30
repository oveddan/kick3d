"""The layout of a contact sheet: one picture with 24 numbered tiles, each a video frame.

As `grid` in contact_exact/pictures.py draws it. All sizes are in pixels.
"""
import numpy as np
from numpy.typing import NDArray

TILES_PER_SHEET = 24
TILES_ACROSS = 4                          # tiles in a row of the sheet, so there are 6 rows
CELL_WIDTH = 480                          # a tile together with its white border
CELL_HEIGHT = 270
BORDER_WIDTH = 2                          # white border on each side of a tile
TILE_WIDTH = CELL_WIDTH - 2 * BORDER_WIDTH
TILE_HEIGHT = CELL_HEIGHT - 2 * BORDER_WIDTH
# The tile's number stands on a black box of 45 x 25 pixels in its top left corner. Leaving out this
# many rows (or columns) of the tile leaves out the box and the JPEG blur round it. Chosen by hand.
ROWS_HIDDEN_BY_NUMBER = 28
COLUMNS_HIDDEN_BY_NUMBER = 48
# When two tiles are compared, this much of the right and bottom edge is left out as well, because
# the JPEG blurs the white border into it.
EDGE_MARGIN = 4

ColourImage = NDArray[np.uint8]    # shape (height, width, 3), blue-green-red as OpenCV reads it
TileValues = NDArray[np.float64]   # shape (rows, columns, 3), part of a tile, values 0 to 255


def cell_corner(tile_index: int) -> tuple[int, int]:
    """(top, left) of a tile's cell on the sheet, border included. tile_index counts from 0."""
    # Tiles run left to right, then top to bottom.
    row, column = divmod(tile_index, TILES_ACROSS)
    return row * CELL_HEIGHT, column * CELL_WIDTH


def cut_tile(sheet: ColourImage, tile_index: int) -> ColourImage:
    """One tile of a sheet, without its white border. tile_index counts from 0."""
    cell_top, cell_left = cell_corner(tile_index)
    top = cell_top + BORDER_WIDTH
    left = cell_left + BORDER_WIDTH
    return sheet[top:top + TILE_HEIGHT, left:left + TILE_WIDTH]


def comparable_tiles(sheet: ColourImage) -> list[TileValues]:
    """The 24 tiles of a sheet without their number, border and edges, ready to be subtracted."""
    rows = slice(ROWS_HIDDEN_BY_NUMBER, TILE_HEIGHT - EDGE_MARGIN)
    columns = slice(COLUMNS_HIDDEN_BY_NUMBER, TILE_WIDTH - EDGE_MARGIN)
    return [cut_tile(sheet, tile_index)[rows, columns].astype(float)
            for tile_index in range(TILES_PER_SHEET)]
