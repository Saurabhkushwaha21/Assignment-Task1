"""
Collect candidate digit samples from the bowling scoreboard.

This script does NOT assume what digit is present.
It simply extracts content from selected scoreboard cells
and saves them for visual inspection.

No Tesseract is required.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.character_segmenter import (
    CharacterSegmenter,
)
from src.scoreboard_cells import (
    crop_cell,
)


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = Path(
    "data/input/bowling_scoreboard.mp4"
)

OUTPUT_DIR = Path(
    "data/output/digit_candidates"
)

# Frames where scoreboard is visible.
TEST_FRAMES = [
    225,
    300,
    450,
    600,
    750,
    900,
    1050,
    1200,
    1350,
    1605,
]

# Player rows:
# 0 = J
# 1 = V
# 2 = P
# 3 = T

PLAYER_ROWS = [
    0,
    1,
    2,
    3,
]

# Bowling frames
FRAME_NUMBERS = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
]


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("DIGIT CANDIDATE EXTRACTION")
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

    total_saved = 0

    for frame_number in TEST_FRAMES:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number,
        )

        success, frame = cap.read()

        if not success:
            print(
                f"Skipping frame {frame_number}"
            )
            continue

        # ----------------------------------------------------
        # Process every player and bowling frame
        # ----------------------------------------------------

        for player_row in PLAYER_ROWS:

            for score_frame in FRAME_NUMBERS:

                try:

                    cell = crop_cell(
                        frame,
                        player_row,
                        score_frame,
                    )

                except ValueError:
                    continue

                if (
                    cell is None
                    or cell.size == 0
                ):
                    continue

                # ------------------------------------------------
                # Segment content
                # ------------------------------------------------

                results = (
                    CharacterSegmenter.segment(
                        cell
                    )
                )

                content = results[
                    "04_content"
                ]

                if (
                    content is None
                    or content.size == 0
                ):
                    continue

                # ------------------------------------------------
                # Create player/frame folder
                # ------------------------------------------------

                player_dir = (
                    OUTPUT_DIR
                    / f"player_{player_row}"
                )

                player_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                filename = (
                    f"frame_{frame_number}_"
                    f"score_{score_frame:02d}.png"
                )

                output_path = (
                    player_dir
                    / filename
                )

                cv2.imwrite(
                    str(output_path),
                    content,
                )

                total_saved += 1

    cap.release()

    print()
    print(
        f"Candidates saved : {total_saved}"
    )

    print(
        f"Output directory : "
        f"{OUTPUT_DIR.resolve()}"
    )

    print("=" * 60)
    print("DIGIT CANDIDATE EXTRACTION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()