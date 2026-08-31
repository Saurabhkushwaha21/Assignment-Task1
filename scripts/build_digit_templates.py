"""
Build digit templates from extracted scoreboard candidates.

This step does NOT assume that every candidate is a valid digit.

It creates normalized candidate images and selects representative
samples based on similarity.

Manual digit labeling is still required before final recognition.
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
    "data/output/digit_templates_review"
)

NORMALIZED_DIR = (
    OUTPUT_DIR / "normalized"
)

CONTACT_SHEET_DIR = (
    OUTPUT_DIR / "contact_sheets"
)

TEMPLATE_SIZE = (
    40,
    60,
)

BATCH_SIZE = 100


# ============================================================
# NORMALIZE
# ============================================================

def normalize_candidate(
    image: np.ndarray,
) -> np.ndarray:

    if image is None or image.size == 0:
        return np.zeros(
            (
                TEMPLATE_SIZE[1],
                TEMPLATE_SIZE[0],
            ),
            dtype=np.uint8,
        )

    # Grayscale
    if len(image.shape) == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

    else:

        gray = image.copy()

    # Resize
    gray = cv2.resize(
        gray,
        TEMPLATE_SIZE,
        interpolation=cv2.INTER_AREA,
    )

    # Mild blur
    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0,
    )

    # Otsu threshold
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY
        + cv2.THRESH_OTSU,
    )

    # Ensure bright foreground
    border = np.concatenate(
        [
            binary[0, :],
            binary[-1, :],
            binary[:, 0],
            binary[:, -1],
        ]
    )

    if np.mean(border) > 127:

        binary = cv2.bitwise_not(
            binary
        )

    # Small morphological cleanup
    kernel = np.ones(
        (2, 2),
        dtype=np.uint8,
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
    )

    return binary


# ============================================================
# LOAD CANDIDATES
# ============================================================

def load_candidates() -> list[Path]:

    if not INPUT_DIR.exists():

        raise FileNotFoundError(
            f"Input directory not found:\n"
            f"{INPUT_DIR.resolve()}"
        )

    paths = sorted(
        INPUT_DIR.rglob("*.png")
    )

    return paths


# ============================================================
# SAVE NORMALIZED CANDIDATES
# ============================================================

def save_normalized(
    paths: list[Path],
) -> list[Path]:

    NORMALIZED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_paths = []

    for index, path in enumerate(paths):

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            continue

        normalized = normalize_candidate(
            image
        )

        output_path = (
            NORMALIZED_DIR
            / f"candidate_{index:04d}.png"
        )

        cv2.imwrite(
            str(output_path),
            normalized,
        )

        output_paths.append(
            output_path
        )

    return output_paths


# ============================================================
# CREATE CONTACT SHEET
# ============================================================

def create_contact_sheet(
    paths: list[Path],
    start_index: int,
) -> np.ndarray:

    columns = 10

    thumb_width = 80
    thumb_height = 90

    cell_width = 100
    cell_height = 115

    rows = (
        len(paths) + columns - 1
    ) // columns

    sheet = np.zeros(
        (
            rows * cell_height,
            columns * cell_width,
        ),
        dtype=np.uint8,
    )

    for local_index, path in enumerate(
        paths
    ):

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            continue

        image = cv2.resize(
            image,
            (
                thumb_width,
                thumb_height,
            ),
            interpolation=cv2.INTER_NEAREST,
        )

        row = (
            local_index // columns
        )

        column = (
            local_index % columns
        )

        x = (
            column * cell_width
            + 10
        )

        y = (
            row * cell_height
            + 5
        )

        sheet[
            y:y + thumb_height,
            x:x + thumb_width,
        ] = image

        number = (
            start_index + local_index
        )

        cv2.putText(
            sheet,
            str(number),
            (
                column * cell_width + 5,
                row * cell_height + 108,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            255,
            1,
            cv2.LINE_AA,
        )

    return sheet


# ============================================================
# CREATE REVIEW SHEETS
# ============================================================

def create_review_sheets(
    paths: list[Path],
) -> None:

    CONTACT_SHEET_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = len(paths)

    sheets = (
        total + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for sheet_number in range(
        sheets
    ):

        start = (
            sheet_number * BATCH_SIZE
        )

        end = min(
            start + BATCH_SIZE,
            total,
        )

        batch = paths[start:end]

        sheet = create_contact_sheet(
            batch,
            start,
        )

        output_path = (
            CONTACT_SHEET_DIR
            / (
                f"templates_review_"
                f"{sheet_number + 1:02d}.png"
            )
        )

        cv2.imwrite(
            str(output_path),
            sheet,
        )

        print(
            f"Review sheet "
            f"{sheet_number + 1}/{sheets} "
            f"-> {output_path.name}"
        )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print("DIGIT TEMPLATE PREPARATION")
    print("=" * 60)

    paths = load_candidates()

    if not paths:

        raise RuntimeError(
            "No digit candidates found."
        )

    print(
        f"Candidates found : {len(paths)}"
    )

    print()
    print(
        "Normalizing candidates..."
    )

    normalized_paths = (
        save_normalized(paths)
    )

    print(
        f"Normalized saved : "
        f"{len(normalized_paths)}"
    )

    print()
    print(
        "Creating review sheets..."
    )

    create_review_sheets(
        normalized_paths
    )

    print()
    print("=" * 60)
    print("TEMPLATE PREPARATION COMPLETE")
    print("=" * 60)

    print(
        "Review directory:"
    )

    print(
        OUTPUT_DIR.resolve()
    )

    print()
    print(
        "Next step:"
    )

    print(
        "Review the normalized candidates "
        "and label representative digits "
        "0-9."
    )


if __name__ == "__main__":
    main()