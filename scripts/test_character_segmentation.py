"""
Test character segmentation on one verified scoreboard cell.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.character_segmenter import (
    CharacterSegmenter,
)
from src.scoreboard_cells import crop_cell


VIDEO_PATH = Path(
    "data/input/bowling_scoreboard.mp4"
)

OUTPUT_DIR = Path(
    "data/output/segmentation"
)

TEST_FRAME = 300

# Verified coordinates
PLAYER_ROW = 0
FRAME_NUMBER = 1


def main() -> None:

    print("=" * 60)
    print("CHARACTER SEGMENTATION TEST")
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
    # Segment character
    # ---------------------------------------------------------

    results = CharacterSegmenter.segment(
        cell
    )

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------

    for name, image in results.items():

        output_path = (
            OUTPUT_DIR
            / f"{name}.png"
        )

        cv2.imwrite(
            str(output_path),
            image,
        )

        print(
            f"Saved: {output_path.name}"
        )

    print()
    print(
        f"Output directory:\n"
        f"{OUTPUT_DIR.resolve()}"
    )

    print("=" * 60)
    print("SEGMENTATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()