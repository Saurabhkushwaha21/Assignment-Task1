"""
Visualize scoreboard cell layout on an actual video frame.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.scoreboard_detector import (
    BoundingBox,
    ScoreboardDetector,
)
from src.scoreboard_layout import (
    Cell,
    ScoreboardLayout,
)
from src.video_reader import VideoReader


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

VIDEO_PATH = (
    PROJECT_ROOT
    / "data"
    / "input"
    / "bowling_scoreboard.mp4"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "output"
)

ROI = BoundingBox(
    x1=40,
    y1=28,
    x2=1880,
    y2=700,
)

# Use a frame where scoreboard is visible.
TARGET_FRAME = 1300


# ---------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------

def draw_cell(
    image,
    cell: Cell,
    roi: BoundingBox,
) -> None:
    """Draw one cell on the original frame."""

    x1 = roi.x1 + cell.x1
    y1 = roi.y1 + cell.y1

    x2 = roi.x1 + cell.x2
    y2 = roi.y1 + cell.y2

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        1,
    )

    label = cell.name

    # Keep labels small so the scoreboard remains visible.
    cv2.putText(
        image,
        label,
        (x1 + 2, y1 + 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.25,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_roi(
    image,
    roi: BoundingBox,
) -> None:
    """Draw scoreboard ROI."""

    cv2.rectangle(
        image,
        (roi.x1, roi.y1),
        (roi.x2, roi.y2),
        (0, 0, 255),
        3,
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main() -> None:
    """Generate layout visualization."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with VideoReader(
        VIDEO_PATH
    ) as reader:

        reader.capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            TARGET_FRAME,
        )

        success, frame = (
            reader.read()
        )

        if not success or frame is None:
            raise RuntimeError(
                f"Unable to read frame "
                f"{TARGET_FRAME}."
            )

    output = frame.copy()

    draw_roi(
        output,
        ROI,
    )

    # Draw all logical OCR cells.
    cells = ScoreboardLayout.create_cells()

    for cell in cells:
        draw_cell(
            output,
            cell,
            ROI,
        )

    # Draw header cells separately.
    header_cells = (
        ScoreboardLayout.create_header_cells()
    )

    for cell in header_cells:
        draw_cell(
            output,
            cell,
            ROI,
        )

    output_path = (
        OUTPUT_DIR
        / "scoreboard_layout.png"
    )

    cv2.imwrite(
        str(output_path),
        output,
    )

    print("\n" + "=" * 60)
    print("SCOREBOARD LAYOUT")
    print("=" * 60)

    print(
        f"Frame             : {TARGET_FRAME}"
    )

    print(
        f"Total OCR cells   : {len(cells)}"
    )

    print(
        f"Header cells      : "
        f"{len(header_cells)}"
    )

    print(
        f"Output            : {output_path}"
    )

    print("=" * 60)

    print("\nLayout summary:")

    for key, value in (
        ScoreboardLayout.summary().items()
    ):
        print(
            f"{key}: {value}"
        )


if __name__ == "__main__":
    main()