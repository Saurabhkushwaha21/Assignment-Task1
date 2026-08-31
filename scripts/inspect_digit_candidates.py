"""
Inspect extracted digit candidates.

The digit candidates are stored inside player-specific
subdirectories:

data/output/digit_candidates/
    player_0/
    player_1/
    player_2/
    player_3/

This script recursively finds all candidate images and creates
contact sheets so that the extracted digit regions can be
visually inspected before recognition.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = Path(
    "data/output/digit_candidates"
)

OUTPUT_DIR = Path(
    "data/output/digit_candidates_inspection"
)

# Number of candidate images in one contact sheet.
BATCH_SIZE = 50

# Contact sheet layout.
COLUMNS = 10

# Thumbnail size.
THUMBNAIL_WIDTH = 120
THUMBNAIL_HEIGHT = 120


# ============================================================
# IMAGE DISCOVERY
# ============================================================

def find_candidate_images() -> list[Path]:
    """
    Recursively find all digit candidate images.

    Candidates may be inside player_0, player_1, etc.
    """

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Digit candidate directory not found:\n"
            f"{INPUT_DIR.resolve()}"
        )

    supported_extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp",
    }

    images = [
        path
        for path in INPUT_DIR.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower()
            in supported_extensions
        )
    ]

    return sorted(images)


# ============================================================
# THUMBNAIL CREATION
# ============================================================

def create_thumbnail(
    image_path: Path,
) -> np.ndarray | None:
    """
    Load one candidate and create a thumbnail.
    """

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        return None

    # --------------------------------------------------------
    # Resize while preserving the original aspect ratio.
    # --------------------------------------------------------

    height, width = image.shape[:2]

    if width <= 0 or height <= 0:
        return None

    scale = min(
        THUMBNAIL_WIDTH / width,
        THUMBNAIL_HEIGHT / height,
    )

    new_width = max(
        1,
        int(width * scale),
    )

    new_height = max(
        1,
        int(height * scale),
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )

    # --------------------------------------------------------
    # Put image inside fixed-size white canvas.
    # --------------------------------------------------------

    canvas = np.ones(
        (
            THUMBNAIL_HEIGHT,
            THUMBNAIL_WIDTH,
        ),
        dtype=np.uint8,
    ) * 255

    offset_x = (
        THUMBNAIL_WIDTH - new_width
    ) // 2

    offset_y = (
        THUMBNAIL_HEIGHT - new_height
    ) // 2

    canvas[
        offset_y:
        offset_y + new_height,
        offset_x:
        offset_x + new_width,
    ] = resized

    # --------------------------------------------------------
    # Convert grayscale to BGR.
    # --------------------------------------------------------

    canvas = cv2.cvtColor(
        canvas,
        cv2.COLOR_GRAY2BGR,
    )

    # --------------------------------------------------------
    # Add border.
    # --------------------------------------------------------

    cv2.rectangle(
        canvas,
        (0, 0),
        (
            THUMBNAIL_WIDTH - 1,
            THUMBNAIL_HEIGHT - 1,
        ),
        (0, 0, 0),
        1,
    )

    # --------------------------------------------------------
    # Add short filename.
    # --------------------------------------------------------

    filename = image_path.stem

    # Keep label short so it fits.
    if len(filename) > 18:
        filename = filename[:18]

    cv2.putText(
        canvas,
        filename,
        (4, THUMBNAIL_HEIGHT - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.30,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )

    return canvas


# ============================================================
# CONTACT SHEET
# ============================================================

def create_contact_sheet(
    image_paths: list[Path],
) -> np.ndarray | None:
    """
    Create a contact sheet from candidate images.
    """

    thumbnails: list[np.ndarray] = []

    for image_path in image_paths:

        thumbnail = create_thumbnail(
            image_path
        )

        if thumbnail is not None:
            thumbnails.append(
                thumbnail
            )

    if not thumbnails:
        return None

    # --------------------------------------------------------
    # Calculate number of rows.
    # --------------------------------------------------------

    rows_count = (
        len(thumbnails) + COLUMNS - 1
    ) // COLUMNS

    rows: list[np.ndarray] = []

    # --------------------------------------------------------
    # Build each row.
    # --------------------------------------------------------

    for row_index in range(rows_count):

        start = (
            row_index * COLUMNS
        )

        end = min(
            start + COLUMNS,
            len(thumbnails),
        )

        row_images = thumbnails[
            start:end
        ]

        # ----------------------------------------------------
        # Fill incomplete row with white images.
        # ----------------------------------------------------

        while len(row_images) < COLUMNS:

            blank = np.ones(
                (
                    THUMBNAIL_HEIGHT,
                    THUMBNAIL_WIDTH,
                    3,
                ),
                dtype=np.uint8,
            ) * 255

            row_images.append(
                blank
            )

        rows.append(
            np.hstack(row_images)
        )

    # --------------------------------------------------------
    # Combine all rows.
    # --------------------------------------------------------

    sheet = np.vstack(rows)

    return sheet


# ============================================================
# SAVE CONTACT SHEETS
# ============================================================

def save_contact_sheets(
    images: list[Path],
) -> int:
    """
    Create and save contact sheets.

    Returns number of sheets created.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sheet_count = 0

    for start in range(
        0,
        len(images),
        BATCH_SIZE,
    ):

        batch = images[
            start:
            start + BATCH_SIZE
        ]

        sheet = create_contact_sheet(
            batch
        )

        if sheet is None:
            continue

        sheet_count += 1

        first_index = start + 1

        last_index = (
            start + len(batch)
        )

        output_path = (
            OUTPUT_DIR
            / (
                f"candidates_"
                f"{first_index:04d}_"
                f"{last_index:04d}.png"
            )
        )

        success = cv2.imwrite(
            str(output_path),
            sheet,
        )

        if not success:
            raise RuntimeError(
                f"Could not save:\n"
                f"{output_path.resolve()}"
            )

        print(
            f"Saved: {output_path}"
        )

    return sheet_count


# ============================================================
# PLAYER SUMMARY
# ============================================================

def print_player_summary(
    images: list[Path],
) -> None:
    """
    Print how many candidates exist for each player.
    """

    counts: dict[str, int] = {}

    for image_path in images:

        # Example:
        # data/output/digit_candidates/player_0/xxx.png

        player_name = image_path.parent.name

        counts[player_name] = (
            counts.get(
                player_name,
                0,
            )
            + 1
        )

    print()
    print("-" * 60)
    print("PLAYER CANDIDATE SUMMARY")
    print("-" * 60)

    for player_name in sorted(
        counts
    ):
        print(
            f"{player_name:10s}: "
            f"{counts[player_name]}"
        )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("DIGIT CANDIDATE INSPECTION")
    print("=" * 60)

    print()
    print(
        f"Input directory:\n"
        f"{INPUT_DIR.resolve()}"
    )

    # --------------------------------------------------------
    # Find candidates recursively.
    # --------------------------------------------------------

    images = find_candidate_images()

    if not images:

        raise RuntimeError(
            "No digit candidate images found.\n\n"
            f"Expected candidates inside:\n"
            f"{INPUT_DIR.resolve()}\n\n"
            "Expected structure:\n"
            "digit_candidates/\n"
            "    player_0/\n"
            "    player_1/\n"
            "    player_2/\n"
            "    player_3/"
        )

    print()
    print(
        f"Candidates found : "
        f"{len(images)}"
    )

    # --------------------------------------------------------
    # Print player distribution.
    # --------------------------------------------------------

    print_player_summary(
        images
    )

    # --------------------------------------------------------
    # Generate contact sheets.
    # --------------------------------------------------------

    print()
    print("-" * 60)
    print("CREATING CONTACT SHEETS")
    print("-" * 60)

    sheet_count = save_contact_sheets(
        images
    )

    # --------------------------------------------------------
    # Final result.
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("DIGIT CANDIDATE INSPECTION COMPLETE")
    print("=" * 60)

    print(
        f"Candidates : {len(images)}"
    )

    print(
        f"Sheets     : {sheet_count}"
    )

    print(
        f"Output     : "
        f"{OUTPUT_DIR.resolve()}"
    )

    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()