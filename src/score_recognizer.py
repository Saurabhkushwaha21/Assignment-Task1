"""
Score recognition without Tesseract.

This module recognizes bowling scoreboard characters using
template matching.

Supported symbols:
    0-9
    X  -> Strike
    /  -> Spare
    -  -> Miss

The recognizer is designed for the calibrated scoreboard video.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

CHARACTERS = [
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "X",
    "/",
    "-",
]


# ============================================================
# RESULT
# ============================================================

@dataclass
class RecognitionResult:
    """Recognition result for one scoreboard cell."""

    character: str
    confidence: float


# ============================================================
# RECOGNIZER
# ============================================================

class ScoreRecognizer:
    """
    Recognize scoreboard characters.

    The first version uses image/template similarity.
    """

    def __init__(
        self,
        template_dir: str | Path = "data/templates",
    ) -> None:

        self.template_dir = Path(
            template_dir
        )

        self.templates: dict[
            str,
            list[np.ndarray],
        ] = {}

        self._load_templates()

    # ========================================================
    # TEMPLATE LOADING
    # ========================================================

    def _load_templates(self) -> None:
        """
        Load character templates.

        Expected structure:

        data/templates/
            0/
                1.png
                2.png
            1/
                1.png
            ...
            X/
                1.png
            /
                1.png
            -/
                1.png
        """

        if not self.template_dir.exists():
            return

        for character in CHARACTERS:

            character_dir = (
                self.template_dir
                / character
            )

            if not character_dir.exists():
                continue

            images = []

            for path in character_dir.glob(
                "*.png"
            ):

                image = cv2.imread(
                    str(path),
                    cv2.IMREAD_GRAYSCALE,
                )

                if image is None:
                    continue

                processed = (
                    self._prepare_template(
                        image
                    )
                )

                images.append(
                    processed
                )

            if images:
                self.templates[
                    character
                ] = images

    # ========================================================
    # IMAGE PREPARATION
    # ========================================================

    def _prepare_template(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Normalize an image to a fixed size.
        """

        if image is None or image.size == 0:
            raise ValueError(
                "Invalid template image."
            )

        if len(image.shape) == 3:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )

        # Normalize size.
        image = cv2.resize(
            image,
            (64, 64),
            interpolation=cv2.INTER_AREA,
        )

        # Normalize intensity.
        image = cv2.normalize(
            image,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        )

        return image

    # ========================================================
    # CELL PREPARATION
    # ========================================================

    def prepare_cell(
        self,
        cell: np.ndarray,
    ) -> np.ndarray:
        """
        Prepare scoreboard cell for recognition.
        """

        if cell is None or cell.size == 0:
            raise ValueError(
                "Invalid scoreboard cell."
            )

        # Convert to grayscale.
        if len(cell.shape) == 3:

            gray = cv2.cvtColor(
                cell,
                cv2.COLOR_BGR2GRAY,
            )

        else:
            gray = cell.copy()

        # Upscale if required.
        if gray.shape[0] < 100:

            gray = cv2.resize(
                gray,
                None,
                fx=4.0,
                fy=4.0,
                interpolation=cv2.INTER_CUBIC,
            )

        # Mild smoothing.
        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0,
        )

        return gray

    # ========================================================
    # CHARACTER REGION
    # ========================================================

    def extract_character_region(
        self,
        cell: np.ndarray,
    ) -> np.ndarray:
        """
        Extract the central character region.

        Score characters are expected to appear near the
        center of each calibrated cell.
        """

        if cell is None or cell.size == 0:
            return cell

        height, width = cell.shape[:2]

        # Ignore outer cell borders.
        margin_x = int(
            width * 0.15
        )

        margin_y = int(
            height * 0.12
        )

        x1 = margin_x
        x2 = width - margin_x

        y1 = margin_y
        y2 = height - margin_y

        return cell[
            y1:y2,
            x1:x2,
        ]

    # ========================================================
    # CONTOUR EXTRACTION
    # ========================================================

    def create_binary_variants(
        self,
        gray: np.ndarray,
    ) -> list[np.ndarray]:
        """
        Create multiple binary representations.

        This is useful because the scoreboard can contain
        both bright and dark characters.
        """

        variants = []

        # Otsu.
        _, otsu = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU,
        )

        variants.append(
            otsu
        )

        # Inverted Otsu.
        variants.append(
            cv2.bitwise_not(otsu)
        )

        # Adaptive threshold.
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            5,
        )

        variants.append(
            adaptive
        )

        variants.append(
            cv2.bitwise_not(
                adaptive
            )
        )

        return variants

    # ========================================================
    # CHARACTER CANDIDATE
    # ========================================================

    def find_character(
        self,
        binary: np.ndarray,
    ) -> np.ndarray | None:
        """
        Find the most likely character contour.
        """

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            return None

        height, width = binary.shape[:2]

        candidates = []

        for contour in contours:

            x, y, w, h = cv2.boundingRect(
                contour
            )

            area = w * h

            # Ignore tiny noise.
            if area < 20:
                continue

            # Ignore very large regions.
            if area > width * height * 0.8:
                continue

            # Character should have reasonable height.
            if h < height * 0.20:
                continue

            candidates.append(
                (
                    area,
                    x,
                    y,
                    w,
                    h,
                )
            )

        if not candidates:
            return None

        # Largest useful candidate.
        candidates.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        _, x, y, w, h = candidates[0]

        return binary[
            y:y + h,
            x:x + w,
        ]

    # ========================================================
    # TEMPLATE COMPARISON
    # ========================================================

    def compare(
        self,
        image: np.ndarray,
        template: np.ndarray,
    ) -> float:
        """
        Calculate normalized similarity.
        """

        image = self._prepare_template(
            image
        )

        template = self._prepare_template(
            template
        )

        result = cv2.matchTemplate(
            image,
            template,
            cv2.TM_CCOEFF_NORMED,
        )

        return float(
            result.max()
        )

    # ========================================================
    # RECOGNITION
    # ========================================================

    def recognize(
        self,
        cell: np.ndarray,
    ) -> RecognitionResult:
        """
        Recognize a scoreboard character.
        """

        if not self.templates:

            return RecognitionResult(
                character="?",
                confidence=0.0,
            )

        gray = self.prepare_cell(
            cell
        )

        region = (
            self.extract_character_region(
                gray
            )
        )

        variants = (
            self.create_binary_variants(
                region
            )
        )

        best_character = "?"
        best_confidence = 0.0

        for binary in variants:

            character_image = (
                self.find_character(
                    binary
                )
            )

            if character_image is None:
                continue

            for character, templates in (
                self.templates.items()
            ):

                for template in templates:

                    confidence = (
                        self.compare(
                            character_image,
                            template,
                        )
                    )

                    if (
                        confidence
                        > best_confidence
                    ):

                        best_confidence = (
                            confidence
                        )

                        best_character = (
                            character
                        )

        return RecognitionResult(
            character=best_character,
            confidence=best_confidence,
        )