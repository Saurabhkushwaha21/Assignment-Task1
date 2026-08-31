"""
Digit template utilities for the bowling scoreboard.

This module extracts the character/content region from a scoreboard
cell and prepares it as a normalized image that can later be used
for template-based digit recognition.

No Tesseract is required.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


# ============================================================
# TEMPLATE CONFIGURATION
# ============================================================

TEMPLATE_WIDTH = 64
TEMPLATE_HEIGHT = 96

TEMPLATE_SIZE = (
    TEMPLATE_WIDTH,
    TEMPLATE_HEIGHT,
)


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_digit(
    image: np.ndarray,
) -> np.ndarray:
    """
    Normalize one digit image to a fixed size.

    The function:
    1. Converts to grayscale.
    2. Thresholds the image.
    3. Finds the useful foreground region.
    4. Crops it.
    5. Adds padding.
    6. Resizes to a fixed template size.
    """

    if image is None or image.size == 0:
        raise ValueError(
            "Cannot normalize an empty image."
        )

    # --------------------------------------------------------
    # Grayscale
    # --------------------------------------------------------

    if len(image.shape) == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

    else:

        gray = image.copy()

    # --------------------------------------------------------
    # Small blur
    # --------------------------------------------------------

    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0,
    )

    # --------------------------------------------------------
    # Binary threshold
    # --------------------------------------------------------

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY
        + cv2.THRESH_OTSU,
    )

    # --------------------------------------------------------
    # Check both polarities.
    #
    # We want the smaller meaningful foreground.
    # --------------------------------------------------------

    white_pixels = cv2.countNonZero(
        binary
    )

    inverse = cv2.bitwise_not(
        binary
    )

    inverse_white_pixels = cv2.countNonZero(
        inverse
    )

    total_pixels = binary.shape[0] * binary.shape[1]

    # Avoid selecting a nearly completely white image.
    if white_pixels > total_pixels * 0.75:
        binary = inverse

    elif (
        inverse_white_pixels
        < white_pixels
    ):
        binary = inverse

    # --------------------------------------------------------
    # Find contours
    # --------------------------------------------------------

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(
            contour
        )

        area = w * h

        # Ignore tiny noise.
        if area < 15:
            continue

        boxes.append(
            (x, y, w, h)
        )

    # --------------------------------------------------------
    # Crop foreground
    # --------------------------------------------------------

    if boxes:

        x1 = min(
            box[0]
            for box in boxes
        )

        y1 = min(
            box[1]
            for box in boxes
        )

        x2 = max(
            box[0] + box[2]
            for box in boxes
        )

        y2 = max(
            box[1] + box[3]
            for box in boxes
        )

        padding = 4

        x1 = max(
            0,
            x1 - padding,
        )

        y1 = max(
            0,
            y1 - padding,
        )

        x2 = min(
            binary.shape[1],
            x2 + padding,
        )

        y2 = min(
            binary.shape[0],
            y2 + padding,
        )

        binary = binary[
            y1:y2,
            x1:x2,
        ]

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    normalized = cv2.resize(
        binary,
        TEMPLATE_SIZE,
        interpolation=cv2.INTER_AREA,
    )

    return normalized


# ============================================================
# SAVE TEMPLATE
# ============================================================

def save_template(
    image: np.ndarray,
    digit: str,
    output_dir: str | Path,
    name: str,
) -> Path:
    """
    Normalize and save a digit template.
    """

    if digit not in "0123456789":
        raise ValueError(
            "digit must be between 0 and 9."
        )

    output_dir = Path(
        output_dir
    )

    digit_dir = (
        output_dir / digit
    )

    digit_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    normalized = normalize_digit(
        image
    )

    output_path = (
        digit_dir / f"{name}.png"
    )

    success = cv2.imwrite(
        str(output_path),
        normalized,
    )

    if not success:
        raise RuntimeError(
            f"Could not save template: "
            f"{output_path}"
        )

    return output_path


# ============================================================
# LOAD TEMPLATES
# ============================================================

def load_templates(
    template_dir: str | Path,
) -> dict[str, list[np.ndarray]]:
    """
    Load all saved digit templates.

    Returns
    -------
    dict
        Example:

        {
            "0": [image1, image2],
            "1": [image1],
            ...
        }
    """

    template_dir = Path(
        template_dir
    )

    templates: dict[
        str,
        list[np.ndarray]
    ] = {}

    for digit in "0123456789":

        digit_dir = (
            template_dir / digit
        )

        if not digit_dir.exists():
            continue

        images = []

        for image_path in sorted(
            digit_dir.glob("*.png")
        ):

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE,
            )

            if image is None:
                continue

            images.append(
                image
            )

        if images:
            templates[digit] = images

    return templates