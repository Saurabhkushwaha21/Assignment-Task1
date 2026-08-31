"""
Tesseract-free digit recognizer for the bowling scoreboard.

Approach
--------
1. Normalize candidate digit images.
2. Convert them into binary representations.
3. Compare candidates against learned digit templates.
4. Return digit + confidence.
5. Keep recognition independent from scoreboard extraction.

No Tesseract is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

TEMPLATE_SIZE = (40, 60)

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
}


# ============================================================
# RESULT
# ============================================================

@dataclass
class DigitPrediction:
    digit: int | None
    confidence: float
    distance: float


# ============================================================
# DIGIT RECOGNIZER
# ============================================================

class DigitRecognizer:
    """
    Tesseract-free digit recognizer.

    Templates are learned from labelled digit images.
    """

    def __init__(
        self,
        template_size: tuple[int, int] = TEMPLATE_SIZE,
    ) -> None:

        self.template_size = template_size

        self.templates: dict[
            int,
            list[np.ndarray],
        ] = {}

    # ========================================================
    # IMAGE LOADING
    # ========================================================

    @staticmethod
    def load_image(
        path: str | Path,
    ) -> np.ndarray:

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            raise ValueError(
                f"Could not read image:\n{path}"
            )

        return image

    # ========================================================
    # NORMALIZATION
    # ========================================================

    def normalize(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Normalize a digit candidate.

        Steps:
        grayscale
        ↓
        contrast normalization
        ↓
        threshold
        ↓
        crop foreground
        ↓
        resize
        """

        if image is None or image.size == 0:
            raise ValueError(
                "Empty digit image."
            )

        # ----------------------------------------------------
        # Ensure grayscale
        # ----------------------------------------------------

        if len(image.shape) == 3:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )

        # ----------------------------------------------------
        # Resize first for stable processing
        # ----------------------------------------------------

        image = cv2.resize(
            image,
            None,
            fx=2.0,
            fy=2.0,
            interpolation=cv2.INTER_CUBIC,
        )

        # ----------------------------------------------------
        # Mild blur
        # ----------------------------------------------------

        image = cv2.GaussianBlur(
            image,
            (3, 3),
            0,
        )

        # ----------------------------------------------------
        # Otsu threshold
        # ----------------------------------------------------

        _, binary = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU,
        )

        # ----------------------------------------------------
        # Determine foreground orientation.
        #
        # We want digit/character as WHITE
        # and background as BLACK.
        # ----------------------------------------------------

        border_pixels = np.concatenate(
            [
                binary[0, :],
                binary[-1, :],
                binary[:, 0],
                binary[:, -1],
            ]
        )

        if np.mean(border_pixels) > 127:
            binary = cv2.bitwise_not(
                binary
            )

        # ----------------------------------------------------
        # Find foreground bounding box
        # ----------------------------------------------------

        points = cv2.findNonZero(
            binary
        )

        if points is None:

            return np.zeros(
                (
                    self.template_size[1],
                    self.template_size[0],
                ),
                dtype=np.uint8,
            )

        x, y, w, h = cv2.boundingRect(
            points
        )

        # ----------------------------------------------------
        # Crop digit
        # ----------------------------------------------------

        digit = binary[
            y:y + h,
            x:x + w,
        ]

        # ----------------------------------------------------
        # Add padding
        # ----------------------------------------------------

        padding = 8

        digit = cv2.copyMakeBorder(
            digit,
            padding,
            padding,
            padding,
            padding,
            cv2.BORDER_CONSTANT,
            value=0,
        )

        # ----------------------------------------------------
        # Resize to standard size
        # ----------------------------------------------------

        digit = cv2.resize(
            digit,
            self.template_size,
            interpolation=cv2.INTER_AREA,
        )

        # ----------------------------------------------------
        # Binary cleanup
        # ----------------------------------------------------

        _, digit = cv2.threshold(
            digit,
            127,
            255,
            cv2.THRESH_BINARY,
        )

        return digit

    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    @staticmethod
    def extract_features(
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Convert normalized digit into a compact feature vector.

        Features:
        - binary pixels
        - horizontal projection
        - vertical projection
        """

        binary = (
            image.astype(
                np.float32
            )
            / 255.0
        )

        horizontal = np.mean(
            binary,
            axis=1,
        )

        vertical = np.mean(
            binary,
            axis=0,
        )

        pixels = binary.flatten()

        return np.concatenate(
            [
                pixels,
                horizontal,
                vertical,
            ]
        )

    # ========================================================
    # ADD TEMPLATE
    # ========================================================

    def add_template(
        self,
        digit: int,
        image: np.ndarray,
    ) -> None:

        if digit < 0 or digit > 9:
            raise ValueError(
                f"Invalid digit: {digit}"
            )

        normalized = self.normalize(
            image
        )

        features = self.extract_features(
            normalized
        )

        self.templates.setdefault(
            digit,
            [],
        ).append(features)

    # ========================================================
    # LOAD LABELED DATASET
    # ========================================================

    def load_labeled_dataset(
        self,
        dataset_dir: str | Path,
    ) -> int:
        """
        Load labelled digit images.

        Expected structure:

        dataset/
            0/
                image1.png
                image2.png
            1/
                image1.png
            ...
            9/
                image1.png
        """

        dataset_dir = Path(
            dataset_dir
        )

        if not dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found:\n"
                f"{dataset_dir.resolve()}"
            )

        count = 0

        for digit in range(10):

            digit_dir = (
                dataset_dir
                / str(digit)
            )

            if not digit_dir.exists():
                continue

            for path in sorted(
                digit_dir.iterdir()
            ):

                if (
                    not path.is_file()
                    or path.suffix.lower()
                    not in SUPPORTED_EXTENSIONS
                ):
                    continue

                try:

                    image = self.load_image(
                        path
                    )

                    self.add_template(
                        digit,
                        image,
                    )

                    count += 1

                except Exception:
                    continue

        return count

    # ========================================================
    # DISTANCE
    # ========================================================

    @staticmethod
    def feature_distance(
        a: np.ndarray,
        b: np.ndarray,
    ) -> float:
        """
        Mean absolute feature distance.
        """

        return float(
            np.mean(
                np.abs(a - b)
            )
        )

    # ========================================================
    # PREDICT
    # ========================================================

    def predict(
        self,
        image: np.ndarray,
    ) -> DigitPrediction:

        if not self.templates:
            raise RuntimeError(
                "No digit templates loaded."
            )

        normalized = self.normalize(
            image
        )

        features = self.extract_features(
            normalized
        )

        digit_distances: dict[
            int,
            float,
        ] = {}

        # ----------------------------------------------------
        # Compare against every template.
        # ----------------------------------------------------

        for digit, templates in (
            self.templates.items()
        ):

            distances = [
                self.feature_distance(
                    features,
                    template,
                )
                for template in templates
            ]

            if distances:
                digit_distances[digit] = min(
                    distances
                )

        if not digit_distances:

            return DigitPrediction(
                digit=None,
                confidence=0.0,
                distance=float("inf"),
            )

        # ----------------------------------------------------
        # Best and second-best match
        # ----------------------------------------------------

        ranked = sorted(
            digit_distances.items(),
            key=lambda item: item[1],
        )

        best_digit, best_distance = (
            ranked[0]
        )

        if len(ranked) > 1:

            second_distance = (
                ranked[1][1]
            )

        else:
            second_distance = (
                best_distance + 1.0
            )

        # ----------------------------------------------------
        # Convert distance into confidence.
        #
        # This is a relative confidence, not
        # a probability.
        # ----------------------------------------------------

        confidence = (
            second_distance
            - best_distance
        ) / max(
            second_distance,
            1e-6,
        )

        confidence = float(
            np.clip(
                confidence,
                0.0,
                1.0,
            )
        )

        return DigitPrediction(
            digit=int(best_digit),
            confidence=confidence,
            distance=float(
                best_distance
            ),
        )

    # ========================================================
    # PREDICT FILE
    # ========================================================

    def predict_file(
        self,
        path: str | Path,
    ) -> DigitPrediction:

        image = self.load_image(
            path
        )

        return self.predict(
            image
        )

    # ========================================================
    # SAVE NORMALIZED IMAGE
    # ========================================================

    def save_normalized(
        self,
        image: np.ndarray,
        output_path: str | Path,
    ) -> None:

        normalized = self.normalize(
            image
        )

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(
            str(output_path),
            normalized,
        )