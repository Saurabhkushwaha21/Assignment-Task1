"""
Analyze the input bowling scoreboard video.

This script reports:
- resolution
- FPS
- frame count
- duration
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


# Allow importing src when this script is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.video_reader import VideoReader


def configure_logging() -> None:
    """Configure application logging."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )


def main() -> None:
    """Analyze video metadata."""

    configure_logging()

    video_path = (
        PROJECT_ROOT
        / "data"
        / "input"
        / "bowling_scoreboard.mp4"
    )

    with VideoReader(video_path) as reader:

        metadata = reader.metadata

        print("\n" + "=" * 60)
        print("BOWLING SCOREBOARD VIDEO ANALYSIS")
        print("=" * 60)

        print(
            f"Video       : {metadata.path}"
        )

        print(
            f"Resolution  : {metadata.resolution}"
        )

        print(
            f"Width       : {metadata.width}"
        )

        print(
            f"Height      : {metadata.height}"
        )

        print(
            f"FPS         : {metadata.fps:.2f}"
        )

        print(
            f"Frame Count : {metadata.frame_count}"
        )

        print(
            f"Duration    : "
            f"{metadata.duration_seconds:.2f} seconds"
        )

        print("=" * 60)


if __name__ == "__main__":
    main()