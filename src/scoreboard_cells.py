"""
Fixed/calibrated scoreboard cell extraction.

The scoreboard in bowling_scoreboard.mp4 has a stable position
and stable geometry. Therefore, this module uses manually
calibrated coordinates instead of detecting grid lines on every frame.

Coordinate system:
    All coordinates are based on the original 1920x1080 video frame.
"""

from __future__ import annotations

from pathlib import Path

import cv2


# ============================================================
# VIDEO CONFIGURATION
# ============================================================

VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080


# ============================================================
# SCOREBOARD ROI
#
# Original video coordinates
# ============================================================

ROI_X1 = 40
ROI_Y1 = 28

ROI_X2 = 1880
ROI_Y2 = 700


# ============================================================
# SCOREBOARD VERTICAL BOUNDARIES
#
# These are the calibrated vertical grid lines.
#
# Index:
#
# 0  -> left scoreboard boundary
# 1  -> Player column / F1 start
# 2  -> F2 start
# 3  -> F3 start
# 4  -> F4 start
# 5  -> F5 start
# 6  -> F6 start
# 7  -> F7 start
# 8  -> F8 start
# 9  -> F9 start
# 10 -> F10 start
# 11 -> TTL start
# 12 -> right scoreboard boundary
#
# ============================================================

VERTICAL_LINES = [
    40,
    275,
    412,
    554,
    696,
    844,
    986,
    1126,
    1270,
    1410,
    1552,
    1700,
    1880,
]


# ============================================================
# PLAYER SCORE ROWS
#
# These are the actual bowling-score rows.
#
# Player:
#     0 = J
#     1 = V
#     2 = P
#     3 = T
#
# Coordinates are ORIGINAL video coordinates.
# ============================================================

PLAYER_ROWS = {
    0: (145, 205),   # J
    1: (305, 360),   # V
    2: (465, 520),   # P
    3: (625, 700),   # T
}


# ============================================================
# PLAYER NAMES
# ============================================================

PLAYER_NAMES = {
    0: "J",
    1: "V",
    2: "P",
    3: "T",
}


# ============================================================
# EXTRACTION MARGINS
#
# We intentionally move slightly inside each cell.
#
# This prevents vertical/horizontal scoreboard borders
# from entering the OCR image.
# ============================================================

MARGIN_X = 5
MARGIN_Y = 4


# ============================================================
# CELL INFORMATION
# ============================================================

def get_cell_coordinates(
    player_row: int,
    frame_number: int,
) -> tuple[int, int, int, int]:
    """
    Return calibrated coordinates for one scoreboard cell.

    Parameters
    ----------
    player_row:
        0 = J
        1 = V
        2 = P
        3 = T

    frame_number:
        1-10 for bowling frames.

    Returns
    -------
    tuple
        (x1, y1, x2, y2)
    """

    if player_row not in PLAYER_ROWS:
        raise ValueError(
            f"Invalid player row: {player_row}. "
            f"Expected one of {list(PLAYER_ROWS)}."
        )

    if frame_number < 1 or frame_number > 10:
        raise ValueError(
            f"Invalid frame number: {frame_number}. "
            "Expected 1-10."
        )

    # --------------------------------------------------------
    # Vertical boundaries
    # --------------------------------------------------------

    x1 = VERTICAL_LINES[frame_number]
    x2 = VERTICAL_LINES[frame_number + 1]

    # --------------------------------------------------------
    # Horizontal boundaries
    # --------------------------------------------------------

    y1, y2 = PLAYER_ROWS[player_row]

    # --------------------------------------------------------
    # Move inside the cell.
    #
    # This removes scoreboard grid lines.
    # --------------------------------------------------------

    x1 += MARGIN_X
    x2 -= MARGIN_X

    y1 += MARGIN_Y
    y2 -= MARGIN_Y

    return x1, y1, x2, y2


# ============================================================
# ROI EXTRACTION
# ============================================================

def crop_roi(frame):
    """
    Crop the complete calibrated scoreboard ROI.
    """

    if frame is None or frame.size == 0:
        raise ValueError("Invalid frame.")

    height, width = frame.shape[:2]

    # Safety check.
    if width < ROI_X2 or height < ROI_Y2:
        raise ValueError(
            f"Frame size {width}x{height} is smaller than "
            f"required scoreboard coordinates."
        )

    return frame[
        ROI_Y1:ROI_Y2,
        ROI_X1:ROI_X2,
    ]


# ============================================================
# SINGLE FRAME CELL EXTRACTION
# ============================================================

def crop_cell(
    frame,
    player_row: int,
    frame_number: int,
):
    """
    Extract one calibrated bowling-score cell.

    The returned image is still in BGR format.
    """

    if frame is None or frame.size == 0:
        raise ValueError("Invalid frame.")

    x1, y1, x2, y2 = get_cell_coordinates(
        player_row,
        frame_number,
    )

    height, width = frame.shape[:2]

    # --------------------------------------------------------
    # Safety clipping
    # --------------------------------------------------------

    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))

    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Invalid crop coordinates: "
            f"({x1}, {y1}, {x2}, {y2})"
        )

    return frame[
        y1:y2,
        x1:x2,
    ]


# ============================================================
# COMPATIBILITY WRAPPER
# ============================================================

class ScoreboardCell:
    """
    Container for an extracted scoreboard cell.
    """

    def __init__(
        self,
        image,
        player_row: int,
        frame_number: int,
        coordinates: tuple[int, int, int, int],
    ):
        self.image = image
        self.player_row = player_row
        self.frame_number = frame_number
        self.coordinates = coordinates

        self.player_name = PLAYER_NAMES.get(
            player_row,
            str(player_row),
        )


class ScoreboardCellExtractor:
    """
    Main interface used by test_scoreboard_cells.py.

    Uses fixed calibrated scoreboard coordinates.
    """

    def crop_roi(self, frame):
        """
        Extract complete scoreboard ROI.
        """

        return crop_roi(frame)

    def extract_frame_cell(
        self,
        frame,
        player_row: int,
        frame_number: int,
    ) -> ScoreboardCell:
        """
        Extract a single player/frame scoreboard cell.
        """

        coordinates = get_cell_coordinates(
            player_row,
            frame_number,
        )

        image = crop_cell(
            frame,
            player_row,
            frame_number,
        )

        return ScoreboardCell(
            image=image,
            player_row=player_row,
            frame_number=frame_number,
            coordinates=coordinates,
        )

    def preprocess(self, cell):
        """
        Basic preprocessing for visual inspection
        and future OCR.

        This stage intentionally remains conservative.
        """

        if cell is None or cell.size == 0:
            return cell

        # ----------------------------------------------------
        # Convert to grayscale.
        # ----------------------------------------------------

        gray = cv2.cvtColor(
            cell,
            cv2.COLOR_BGR2GRAY,
        )

        # ----------------------------------------------------
        # Upscale.
        #
        # Original cells are relatively small.
        # ----------------------------------------------------

        gray = cv2.resize(
            gray,
            None,
            fx=4.0,
            fy=4.0,
            interpolation=cv2.INTER_CUBIC,
        )

        # ----------------------------------------------------
        # Mild denoising.
        # ----------------------------------------------------

        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0,
        )

        return gray


# ============================================================
# EXTRACT ALL CELLS
# ============================================================

def extract_all_cells(
    frame,
    output_dir: str | Path,
):
    """
    Extract F1-F10 cells for all players.

    Returns a list containing information about every
    successfully extracted cell.
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for player_row in PLAYER_ROWS:

        for frame_number in range(1, 11):

            try:

                cell = crop_cell(
                    frame,
                    player_row,
                    frame_number,
                )

            except ValueError:

                continue

            if cell is None or cell.size == 0:
                continue

            filename = (
                f"row_{player_row}_"
                f"frame_{frame_number}.png"
            )

            output_path = (
                output_dir / filename
            )

            cv2.imwrite(
                str(output_path),
                cell,
            )

            x1, y1, x2, y2 = (
                get_cell_coordinates(
                    player_row,
                    frame_number,
                )
            )

            results.append(
                {
                    "player_row": player_row,
                    "player": PLAYER_NAMES[player_row],
                    "frame": frame_number,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "path": str(output_path),
                }
            )

    return results