"""
Test scoreboard cell preprocessing.

Uses one verified scoreboard cell and saves
all preprocessing variants for visual inspection.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.cell_preprocessor import CellPreprocessor
from src.scoreboard_cells import crop_cell


VIDEO_PATH = Path(
    "data/input/bowling_scoreboard.mp4"
)

OUTPUT_DIR = Path(
    "data/output/preprocessing"
)

TEST_FRAME = 300

# Verified cell:
# Player J, Frame 1
PLAYER_ROW = 0
FRAME_NUMBER = 1


def main() -> None:

    print("=" * 60)
    print("SCOREBOARD CELL PREPROCESSING TEST")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open video."
        )

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        TEST_FRAME,
    )

    success, frame = cap.read()

    cap.release()

    if not success:
        raise RuntimeError(
            f"Could not read frame {TEST_FRAME}."
        )

    # ---------------------------------------------------------
    # Extract verified cell
    # ---------------------------------------------------------

    cell = crop_cell(
        frame,
        PLAYER_ROW,
        FRAME_NUMBER,
    )

    if cell is None or cell.size == 0:
        raise RuntimeError(
            "Extracted cell is empty."
        )

    # ---------------------------------------------------------
    # Generate preprocessing variants
    # ---------------------------------------------------------

    variants = CellPreprocessor.generate(
        cell
    )

    # ---------------------------------------------------------
    # Save images
    # ---------------------------------------------------------

    for name, image in variants.items():

        output_path = (
            OUTPUT_DIR
            / f"{name}.png"
        )

        cv2.imwrite(
            str(output_path),
            image,
        )

        print(
            f"{name}.png"
        )

    print()
    print(
        f"Output directory: "
        f"{OUTPUT_DIR.resolve()}"
    )

    print("=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()