from pathlib import Path

import cv2

from src.scoreboard_cells import (
    ScoreboardCellExtractor,
)


VIDEO_PATH = Path(
    "data/input/bowling_scoreboard.mp4"
)

OUTPUT_DIR = Path(
    "data/output/cells"
)


def main() -> None:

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

    # Frame where scoreboard is clearly visible.
    frame_number = 300

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_number,
    )

    success, frame = cap.read()

    cap.release()

    if not success:
        raise RuntimeError(
            "Could not read frame."
        )

    extractor = ScoreboardCellExtractor()

    # Save complete ROI.
    roi = extractor.crop_roi(frame)

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / "scoreboard_roi.jpg"
        ),
        roi,
    )

    print("=" * 60)
    print("CALIBRATED SCOREBOARD CELL TEST")
    print("=" * 60)

    # Extract selected cells.
    test_cells = [
        (0, 1),   # J - frame 1
        (0, 2),   # J - frame 2
        (0, 3),   # J - frame 3
        (1, 1),   # V - frame 1
        (1, 2),   # V - frame 2
        (2, 1),   # P - frame 1
        (2, 2),   # P - frame 2
        (3, 1),   # T - frame 1
        (3, 2),   # T - frame 2
        (3, 3),   # T - frame 3
        (3, 4),   # T - frame 4
    ]

    for player_row, frame_id in test_cells:

        cell = extractor.extract_frame_cell(
            frame,
            player_row,
            frame_id,
        )

        filename = (
            f"row_{player_row}"
            f"_frame_{frame_id}.png"
        )

        cv2.imwrite(
            str(
                OUTPUT_DIR
                / filename
            ),
            cell.image,
        )

        processed = (
            extractor.preprocess(
                cell.image
            )
        )

        processed_filename = (
            f"row_{player_row}"
            f"_frame_{frame_id}_processed.png"
        )

        cv2.imwrite(
            str(
                OUTPUT_DIR
                / processed_filename
            ),
            processed,
        )

        print(
            f"Player row={player_row}, "
            f"Frame={frame_id} -> "
            f"{filename}"
        )

    print()
    print(
        f"Output directory: "
        f"{OUTPUT_DIR}"
    )

    print("=" * 60)
    print("CELL EXTRACTION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()