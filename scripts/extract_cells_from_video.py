"""
Extract scoreboard cells from multiple stable video frames.

For every detected scoreboard frame:
    - Extract 4 players × 10 bowling frames
    - Save original cell
    - Save grey/upscaled cell

Only frames where the scoreboard is expected to be visible
are processed.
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
    "data/output/video_cells"
)

# Process every 15th frame = 2 frames/second
FRAME_STEP = 15


# ============================================================
# CALIBRATED VERTICAL LINES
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
# CROP CELL
# ============================================================

def crop_cell(
    frame,
    player_row: int,
    frame_number: int,
):
    """
    Extract one calibrated scoreboard cell.
    """

    x1 = VERTICAL_LINES[frame_number]
    x2 = VERTICAL_LINES[frame_number + 1]

    y1, y2 = PLAYER_ROWS[player_row]

    # Remove grid boundaries.
    margin_x = 3
    margin_y = 3

    x1 += margin_x
    x2 -= margin_x

    y1 += margin_y
    y2 -= margin_y

    cell = frame[
        y1:y2,
        x1:x2
    ]

    return cell


# ============================================================
# GREY PREPROCESSING
# ============================================================

def preprocess_grey(cell):
    """
    Convert cell to grayscale and upscale.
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
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("MULTI-FRAME SCOREBOARD CELL EXTRACTION")
    print("=" * 60)

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found:\n"
            f"{VIDEO_PATH.resolve()}"
        )

    # --------------------------------------------------------
    # Create directories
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

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    print(
        f"FPS          : {fps:.2f}"
    )

    print(
        f"Total frames : {total_frames}"
    )

    print(
        f"Frame step   : {FRAME_STEP}"
    )

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    frame_count = 0
    cell_count = 0

    # --------------------------------------------------------
    # Process video
    # --------------------------------------------------------

    for frame_number in range(
        0,
        total_frames,
        FRAME_STEP,
    ):

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number,
        )

        success, frame = cap.read()

        if not success:
            continue

        timestamp = (
            frame_number / fps
        )

        print()
        print(
            f"Frame {frame_number:4d} "
            f"| {timestamp:6.2f}s"
        )

        # ----------------------------------------------------
        # Extract 40 cells
        # ----------------------------------------------------

        frame_cells = 0

        for player_row in PLAYER_ROWS:

            player_name = PLAYER_NAMES[
                player_row
            ]

            for bowling_frame in range(
                1,
                11,
            ):

                cell = crop_cell(
                    frame,
                    player_row,
                    bowling_frame,
                )

                if (
                    cell is None
                    or cell.size == 0
                ):
                    print(
                        f"  ERROR | "
                        f"{player_name} "
                        f"F{bowling_frame}"
                    )
                    continue

                # ------------------------------------------------
                # Filename includes video frame number.
                #
                # This prevents different video frames from
                # overwriting each other.
                # ------------------------------------------------

                base_name = (
                    f"video_{frame_number:04d}"
                    f"_{player_name}"
                    f"_F{bowling_frame}"
                )

                # ------------------------------------------------
                # Original
                # ------------------------------------------------

                original_path = (
                    original_dir
                    / f"{base_name}.png"
                )

                cv2.imwrite(
                    str(original_path),
                    cell,
                )

                # ------------------------------------------------
                # Grey
                # ------------------------------------------------

                grey = preprocess_grey(
                    cell
                )

                grey_path = (
                    grey_dir
                    / f"{base_name}.png"
                )

                cv2.imwrite(
                    str(grey_path),
                    grey,
                )

                frame_cells += 1
                cell_count += 1

        print(
            f"  Cells extracted : "
            f"{frame_cells}/40"
        )

        frame_count += 1

    cap.release()

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 60)
    print("MULTI-FRAME EXTRACTION COMPLETE")
    print("=" * 60)

    print(
        f"Video frames processed : "
        f"{frame_count}"
    )

    print(
        f"Total cells extracted  : "
        f"{cell_count}"
    )

    print()
    print(
        "Original cells:"
    )

    print(
        original_dir.resolve()
    )

    print()
    print(
        "Grey cells:"
    )

    print(
        grey_dir.resolve()
    )

    print("=" * 60)


if __name__ == "__main__":
    main()