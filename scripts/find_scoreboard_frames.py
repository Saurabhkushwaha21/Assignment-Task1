"""
Find candidate scoreboard frames from the input video.

The script creates a contact sheet so that scoreboard-visible
and transition frames can be inspected before defining OCR cells.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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

CONTACT_SHEET_PATH = (
    OUTPUT_DIR
    / "scoreboard_frame_contact_sheet.jpg"
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

# One frame every 0.5 second.
SAMPLE_SECONDS = 0.5

# Number of thumbnails per row.
COLUMNS = 4

# Thumbnail size.
THUMB_WIDTH = 480
THUMB_HEIGHT = 270

# Space reserved for timestamp/frame number.
LABEL_HEIGHT = 35


# ---------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------

def extract_sampled_frames():
    """Extract frames at a fixed time interval."""

    samples = []

    with VideoReader(VIDEO_PATH) as reader:

        fps = reader.metadata.fps
        frame_count = reader.metadata.frame_count

        step = max(
            1,
            int(fps * SAMPLE_SECONDS),
        )

        frame_number = 0

        reader.reset()

        while frame_number < frame_count:

            reader.capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number,
            )

            success, frame = reader.read()

            if not success or frame is None:
                break

            timestamp = frame_number / fps

            samples.append(
                (
                    frame_number,
                    timestamp,
                    frame,
                )
            )

            frame_number += step

    return samples


# ---------------------------------------------------------
# Thumbnail
# ---------------------------------------------------------

def create_thumbnail(
    frame,
    frame_number: int,
    timestamp: float,
):
    """Create a labeled thumbnail."""

    thumbnail = cv2.resize(
        frame,
        (
            THUMB_WIDTH,
            THUMB_HEIGHT,
        ),
        interpolation=cv2.INTER_AREA,
    )

    canvas = cv2.copyMakeBorder(
        thumbnail,
        0,
        LABEL_HEIGHT,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20),
    )

    label = (
        f"Frame: {frame_number} | "
        f"Time: {timestamp:.2f}s"
    )

    cv2.putText(
        canvas,
        label,
        (10, THUMB_HEIGHT + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return canvas


# ---------------------------------------------------------
# Contact sheet
# ---------------------------------------------------------

def create_contact_sheet(
    samples,
):
    """Create a contact sheet from sampled frames."""

    if not samples:
        raise RuntimeError(
            "No frames were extracted."
        )

    rows = (
        len(samples) + COLUMNS - 1
    ) // COLUMNS

    cell_width = THUMB_WIDTH
    cell_height = (
        THUMB_HEIGHT + LABEL_HEIGHT
    )

    sheet = cv2.cvtColor(
        cv2.UMat(
            cell_height * rows,
            cell_width * COLUMNS,
            cv2.CV_8UC3,
        ).get(),
        cv2.COLOR_BGR2RGB,
    )

    # Convert back because OpenCV drawing expects BGR.
    sheet = cv2.cvtColor(
        sheet,
        cv2.COLOR_RGB2BGR,
    )

    for index, (
        frame_number,
        timestamp,
        frame,
    ) in enumerate(samples):

        thumbnail = create_thumbnail(
            frame,
            frame_number,
            timestamp,
        )

        row = index // COLUMNS
        column = index % COLUMNS

        x = column * cell_width
        y = row * cell_height

        sheet[
            y:y + cell_height,
            x:x + cell_width,
        ] = thumbnail

    return sheet


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main() -> None:
    """Generate scoreboard frame contact sheet."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 60)
    print("SCOREBOARD FRAME SEARCH")
    print("=" * 60)

    print(
        f"Video : {VIDEO_PATH}"
    )

    print(
        f"Sampling interval : "
        f"{SAMPLE_SECONDS} seconds"
    )

    samples = extract_sampled_frames()

    print(
        f"Frames sampled : {len(samples)}"
    )

    contact_sheet = (
        create_contact_sheet(
            samples
        )
    )

    success = cv2.imwrite(
        str(CONTACT_SHEET_PATH),
        contact_sheet,
    )

    if not success:
        raise RuntimeError(
            "Failed to save contact sheet."
        )

    print(
        f"\nContact sheet saved to:\n"
        f"{CONTACT_SHEET_PATH}"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()