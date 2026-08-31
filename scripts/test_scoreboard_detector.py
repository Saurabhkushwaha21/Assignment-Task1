"""
Test the scoreboard detector on sampled frames.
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
from src.video_reader import VideoReader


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


def main() -> None:
    """Run detector test."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    detector = ScoreboardDetector(
        configured_roi=ROI,
        min_confidence=0.48,
    )

    detections = []

    with VideoReader(
        VIDEO_PATH
    ) as reader:

        for (
            frame_number,
            timestamp,
            frame,
        ) in reader.iter_frames(
            sample_every=15
        ):

            result = detector.detect(
                frame=frame,
                frame_number=frame_number,
                timestamp_seconds=timestamp,
            )

            detections.append(result)

            output = (
                detector.draw_detection(
                    frame,
                    result,
                )
            )

            output_path = (
                OUTPUT_DIR
                / f"detector_{frame_number:05d}.jpg"
            )

            cv2.imwrite(
                str(output_path),
                output,
            )

    # Temporal smoothing.
    smoothed = (
        detector.smooth_detections(
            detections,
            window_size=5,
        )
    )

    summary = (
        detector.summarize(
            smoothed
        )
    )

    print()
    print("=" * 65)
    print("SCOREBOARD DETECTION")
    print("=" * 65)

    print(
        f"Samples processed : "
        f"{summary['sample_count']}"
    )

    print(
        f"Detected samples  : "
        f"{summary['detected_count']}"
    )

    print(
        f"Detection rate    : "
        f"{summary['detection_rate']:.2%}"
    )

    print(
        f"Mean confidence   : "
        f"{summary['mean_confidence']:.3f}"
    )

    print("=" * 65)

    print()
    print(
        "Sample detection results:"
    )

    for result in smoothed:

        print(
    f"Frame {result.frame_number:4d} "
    f"| "
    f"{result.timestamp_seconds:6.2f}s "
    f"| "
    f"{'SCOREBOARD' if result.detected else 'NO':10s} "
    f"| "
    f"conf={result.confidence:.3f} "
    f"| "
    f"W={result.white_score:.2f} "
    f"Y={result.yellow_score:.2f} "
    f"G={result.grid_score:.2f} "
    f"R={result.row_structure_score:.2f}"
)

    print()
    print(
        f"Debug frames saved to:\n"
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()