from pathlib import Path

import cv2

from src.scoreboard_layout import ScoreboardLayout


VIDEO_PATH = Path(
    "data/input/bowling_scoreboard.mp4"
)


def main() -> None:

    cap = cv2.VideoCapture(
        str(VIDEO_PATH)
    )

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open video."
        )

    # Known scoreboard frame.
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

    # Stable ROI discovered earlier.
    roi = frame[
        28:700,
        40:1880,
    ]

    layout = ScoreboardLayout()

    result = layout.analyse(
        roi
    )

    print("=" * 60)
    print("SCOREBOARD LAYOUT")
    print("=" * 60)

    print(
        "Vertical lines:"
    )

    print(
        result["vertical_lines"]
    )

    print()

    print(
        "Horizontal lines:"
    )

    print(
        result["horizontal_lines"]
    )

    print("=" * 60)


if __name__ == "__main__":
    main()