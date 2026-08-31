"""
Extract all calibrated scoreboard cells.

For every player and every bowling frame:
    - Save original cell
    - Save grey/upscaled cell

Total:
    4 players × 10 frames = 40 cells
    40 original images
    40 grey images
"""

from __future__ import annotations

from pathlib import Path

import cv2


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = Path(
    "data/input/bowling_scoreboard.mp4"
)

OUTPUT_DIR = Path(
    "data/output/all_cells"
)

TEST_FRAME = 300


# ============================================================
# CALIBRATED SCOREBOARD COORDINATES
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
# CALIBRATED PLAYER ROWS
# ============================================================

PLAYER_ROWS = {
    0: (145, 205),   # J
    1: (305, 360),   # V
    2: (465, 520),   # P
    3: (625, 700),   # T
}


PLAYER_NAMES = {
    0: "J",
    1: "V",
    2: "P",
    3: "T",
}


# ============================================================
# CELL EXTRACTION
# ============================================================

def crop_cell(
    frame,
    player_row: int,
    frame_number: int,
):
    """
    Extract one calibrated scoreboard cell.

    frame_number:
        1-10
    """

    if player_row not in PLAYER_ROWS:
        raise ValueError(
            f"Invalid player row: {player_row}"
        )

    if not 1 <= frame_number <= 10:
        raise ValueError(
            f"Invalid frame number: {frame_number}"
        )

    # --------------------------------------------------------
    # X boundaries
    # --------------------------------------------------------

    x1 = VERTICAL_LINES[frame_number]
    x2 = VERTICAL_LINES[frame_number + 1]

    # --------------------------------------------------------
    # Y boundaries
    # --------------------------------------------------------

    y1, y2 = PLAYER_ROWS[player_row]

    # --------------------------------------------------------
    # Small margin to remove grid lines
    # --------------------------------------------------------

    margin_x = 3
    margin_y = 3

    x1 += margin_x
    x2 -= margin_x

    y1 += margin_y
    y2 -= margin_y

    return frame[y1:y2, x1:x2]


# ============================================================
# GREY PREPROCESSING
# ============================================================

def preprocess_grey(cell):
    """
    Convert cell to grayscale and upscale.

    This is the preprocessing that was visually
    confirmed as correct.
    """

    gray = cv2.cvtColor(
        cell,
        cv2.COLOR_BGR2GRAY,
    )

    gray = cv2.resize(
        gray,
        None,
        fx=3.0,
        fy=3.0,
        interpolation=cv2.INTER_CUBIC,
    )

    return gray


# ============================================================
# SAVE IMAGE
# ============================================================

def save_image(
    image,
    path: Path,
):
    success = cv2.imwrite(
        str(path),
        image,
    )

    if not success:
        raise RuntimeError(
            f"Could not save image:\n{path}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("ALL SCOREBOARD CELLS EXTRACTION")
    print("=" * 60)

    print(
        f"Video frame : {TEST_FRAME}"
    )

    print(
        "Players     : 4"
    )

    print(
        "Frames      : 10"
    )

    print(
        "Total cells : 40"
    )

    print("=" * 60)

    # --------------------------------------------------------
    # Check video
    # --------------------------------------------------------

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found:\n"
            f"{VIDEO_PATH.resolve()}"
        )

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    original_dir = (
        OUTPUT_DIR / "original"
    )

    grey_dir = (
        OUTPUT_DIR / "grey"
    )

    original_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    grey_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open video."
        )

    # --------------------------------------------------------
    # Read test frame
    # --------------------------------------------------------

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        TEST_FRAME,
    )

    success, frame = cap.read()

    cap.release()

    if not success:
        raise RuntimeError(
            f"Could not read frame "
            f"{TEST_FRAME}."
        )

    # --------------------------------------------------------
    # Extract all cells
    # --------------------------------------------------------

    total_original = 0
    total_grey = 0

    for player_row in PLAYER_ROWS:

        player_name = PLAYER_NAMES[
            player_row
        ]

        for frame_number in range(1, 11):

            cell = crop_cell(
                frame,
                player_row,
                frame_number,
            )

            # ------------------------------------------------
            # Validate cell
            # ------------------------------------------------

            if (
                cell is None
                or cell.size == 0
            ):
                print(
                    f"ERROR | "
                    f"{player_name} | "
                    f"F{frame_number} | "
                    f"EMPTY CELL"
                )

                continue

            # ------------------------------------------------
            # Filename
            # ------------------------------------------------

            filename = (
                f"{player_name}"
                f"_F{frame_number}"
            )

            # ------------------------------------------------
            # Original
            # ------------------------------------------------

            original_path = (
                original_dir
                / f"{filename}.png"
            )

            save_image(
                cell,
                original_path,
            )

            total_original += 1

            # ------------------------------------------------
            # Grey
            # ------------------------------------------------

            grey = preprocess_grey(
                cell
            )

            grey_path = (
                grey_dir
                / f"{filename}.png"
            )

            save_image(
                grey,
                grey_path,
            )

            total_grey += 1

            print(
                f"OK | "
                f"Player={player_name} | "
                f"Frame=F{frame_number}"
            )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()
    print("=" * 60)
    print("EXTRACTION COMPLETE")
    print("=" * 60)

    print(
        f"Original cells : "
        f"{total_original}/40"
    )

    print(
        f"Grey cells     : "
        f"{total_grey}/40"
    )

    print()
    print(
        "Original images:"
    )

    print(
        original_dir.resolve()
    )

    print()
    print(
        "Grey images:"
    )

    print(
        grey_dir.resolve()
    )

    print("=" * 60)


if __name__ == "__main__":
    main()