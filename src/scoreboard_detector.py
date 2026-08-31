"""
Scoreboard detector for the bowling scoreboard video.

The video has a fixed scoreboard position, but the scoreboard
periodically disappears and is replaced by:

    - bowling scenes
    - pin animations
    - OPEN animation
    - STRIKE animation

The detector therefore uses the visual structure of the actual
scoreboard instead of relying only on generic edge density.

Main signals:

1. White table-cell regions
2. Yellow active-player row
3. Bright horizontal/vertical table lines
4. Scoreboard rectangular structure
5. Temporal smoothing

The implementation is intentionally designed around the supplied
assessment video where the scoreboard position is stable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


logger = logging.getLogger(__name__)


# ============================================================
# Bounding box
# ============================================================


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        """Return width."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Return height."""
        return self.y2 - self.y1

    def as_tuple(
        self,
    ) -> tuple[int, int, int, int]:
        """Return coordinates."""
        return (
            self.x1,
            self.y1,
            self.x2,
            self.y2,
        )

    def clamp(
        self,
        frame_width: int,
        frame_height: int,
    ) -> "BoundingBox":
        """Clamp box to frame boundaries."""

        return BoundingBox(
            x1=max(
                0,
                min(self.x1, frame_width),
            ),
            y1=max(
                0,
                min(self.y1, frame_height),
            ),
            x2=max(
                0,
                min(self.x2, frame_width),
            ),
            y2=max(
                0,
                min(self.y2, frame_height),
            ),
        )


# ============================================================
# Detection result
# ============================================================


@dataclass
class DetectionResult:
    """Result produced by the scoreboard detector."""

    detected: bool
    bbox: BoundingBox | None

    confidence: float

    white_score: float
    yellow_score: float
    grid_score: float
    row_structure_score: float

    frame_number: int
    timestamp_seconds: float

    method: str

    def to_dict(self) -> dict:
        """Convert result to dictionary."""

        return {
            "detected": self.detected,
            "bbox": (
                list(self.bbox.as_tuple())
                if self.bbox is not None
                else None
            ),
            "confidence": round(
                self.confidence,
                4,
            ),
            "white_score": round(
                self.white_score,
                4,
            ),
            "yellow_score": round(
                self.yellow_score,
                4,
            ),
            "grid_score": round(
                self.grid_score,
                4,
            ),
            "row_structure_score": round(
                self.row_structure_score,
                4,
            ),
            "frame_number": self.frame_number,
            "timestamp_seconds": round(
                self.timestamp_seconds,
                3,
            ),
            "method": self.method,
        }


# ============================================================
# Detector
# ============================================================


class ScoreboardDetector:
    """
    Detect the fixed-position bowling scoreboard.

    Original video resolution:

        1920 x 1080

    Approximate scoreboard ROI:

        x1 = 40
        y1 = 28
        x2 = 1880
        y2 = 700
    """

    DEFAULT_ROI = BoundingBox(
        40,
        28,
        1880,
        700,
    )

    # This is deliberately lower than the old threshold because
    # the new confidence calculation is more discriminative.
    DEFAULT_THRESHOLD = 0.50

    def __init__(
        self,
        configured_roi: BoundingBox | None = None,
        min_confidence: float = DEFAULT_THRESHOLD,
    ) -> None:

        self.configured_roi = (
            configured_roi
            or self.DEFAULT_ROI
        )

        self.min_confidence = (
            min_confidence
        )

        logger.info(
            "Scoreboard detector initialized | "
            "ROI=%s | threshold=%.2f",
            self.configured_roi.as_tuple(),
            self.min_confidence,
        )

    # ========================================================
    # ROI
    # ========================================================

    def crop_roi(
        self,
        frame: np.ndarray,
    ) -> np.ndarray:
        """Crop the scoreboard ROI."""

        if frame is None or frame.size == 0:
            raise ValueError(
                "Input frame is empty."
            )

        height, width = frame.shape[:2]

        roi = self.configured_roi.clamp(
            width,
            height,
        )

        crop = frame[
            roi.y1:roi.y2,
            roi.x1:roi.x2,
        ]

        if crop.size == 0:
            raise ValueError(
                "Scoreboard ROI is empty."
            )

        return crop

    # ========================================================
    # Bright / white mask
    # ========================================================

    @staticmethod
    def create_white_mask(
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Detect bright low-saturation pixels.

        Scoreboard contains large white table areas and white
        score text.

        Pins also contain white pixels, therefore the score is
        based on distribution rather than raw percentage alone.
        """

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        lower = np.array(
            [0, 0, 150],
            dtype=np.uint8,
        )

        upper = np.array(
            [180, 75, 255],
            dtype=np.uint8,
        )

        mask = cv2.inRange(
            hsv,
            lower,
            upper,
        )

        return mask

    # ========================================================
    # Yellow mask
    # ========================================================

    @staticmethod
    def create_yellow_mask(
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Detect yellow scoreboard active-player row.

        The supplied scoreboard visibly contains a yellow
        highlighted player row.
        """

        hsv = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV,
        )

        lower = np.array(
            [20, 80, 100],
            dtype=np.uint8,
        )

        upper = np.array(
            [40, 255, 255],
            dtype=np.uint8,
        )

        mask = cv2.inRange(
            hsv,
            lower,
            upper,
        )

        return mask

    # ========================================================
    # White distribution score
    # ========================================================

    @staticmethod
    def calculate_white_score(
        white_mask: np.ndarray,
    ) -> float:
        """
        Score white table structure.

        A scoreboard has multiple horizontal rows containing
        white cells.

        A pin scene usually has white objects concentrated in
        smaller disconnected regions.
        """

        height, width = white_mask.shape

        # Divide ROI into horizontal bands.
        bands = 12

        band_height = height // bands

        row_scores = []

        for i in range(bands):

            y1 = i * band_height

            y2 = (
                height
                if i == bands - 1
                else (i + 1) * band_height
            )

            band = white_mask[
                y1:y2
            ]

            ratio = (
                np.count_nonzero(band)
                / float(band.size)
            )

            row_scores.append(ratio)

        # Number of bands with meaningful white coverage.
        strong_bands = sum(
            score > 0.10
            for score in row_scores
        )

        # Scoreboard normally has several such bands.
        score = min(
            1.0,
            strong_bands / 5.0,
        )

        return float(score)

    # ========================================================
    # Yellow score
    # ========================================================

    @staticmethod
    def calculate_yellow_score(
        yellow_mask: np.ndarray,
    ) -> float:
        """
        Detect the characteristic yellow active-player row.

        The important property is not merely yellow pixels,
        but a reasonably wide horizontal yellow region.
        """

        height, width = yellow_mask.shape

        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(30, int(width * 0.08)),
                1,
            ),
        )

        connected = cv2.morphologyEx(
            yellow_mask,
            cv2.MORPH_CLOSE,
            horizontal_kernel,
        )

        row_projection = (
            np.count_nonzero(
                connected,
                axis=1,
            )
            / float(width)
        )

        # A row with substantial yellow coverage.
        strong_rows = (
            row_projection > 0.20
        )

        count = int(
            np.count_nonzero(
                strong_rows
            )
        )

        # The highlighted row is normally several pixels tall.
        score = min(
            1.0,
            count / 15.0,
        )

        return float(score)

    # ========================================================
    # Grid detection
    # ========================================================

    @staticmethod
    def calculate_grid_score(
        image: np.ndarray,
    ) -> float:
        """
        Detect the scoreboard table grid.

        Instead of relying on Canny alone, this function searches
        for bright elongated lines using thresholded grayscale
        information.
        """

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        # Bright pixels.
        bright = cv2.inRange(
            gray,
            160,
            255,
        )

        height, width = bright.shape

        # ----------------------------------------------------
        # Vertical lines
        # ----------------------------------------------------

        vertical_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                1,
                max(
                    15,
                    int(height * 0.18),
                ),
            ),
        )

        vertical = cv2.morphologyEx(
            bright,
            cv2.MORPH_OPEN,
            vertical_kernel,
        )

        vertical_projection = (
            np.count_nonzero(
                vertical,
                axis=0,
            )
            / float(height)
        )

        vertical_peaks = (
            vertical_projection > 0.10
        )

        vertical_count = int(
            np.count_nonzero(
                vertical_peaks
            )
        )

        vertical_score = min(
            1.0,
            vertical_count / 10.0,
        )

        # ----------------------------------------------------
        # Horizontal lines
        # ----------------------------------------------------

        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(
                    40,
                    int(width * 0.15),
                ),
                1,
            ),
        )

        horizontal = cv2.morphologyEx(
            bright,
            cv2.MORPH_OPEN,
            horizontal_kernel,
        )

        horizontal_projection = (
            np.count_nonzero(
                horizontal,
                axis=1,
            )
            / float(width)
        )

        horizontal_peaks = (
            horizontal_projection > 0.10
        )

        horizontal_count = int(
            np.count_nonzero(
                horizontal_peaks
            )
        )

        horizontal_score = min(
            1.0,
            horizontal_count / 8.0,
        )

        # Combined grid score.
        score = (
            0.55 * vertical_score
            + 0.45 * horizontal_score
        )

        return float(
            max(
                0.0,
                min(
                    1.0,
                    score,
                ),
            )
        )

    # ========================================================
    # Row structure
    # ========================================================

    @staticmethod
    def calculate_row_structure_score(
        white_mask: np.ndarray,
    ) -> float:
        """
        Check whether bright pixels form long horizontal rows.

        This helps distinguish scoreboard cells from isolated
        white bowling pins.
        """

        height, width = white_mask.shape

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(
                    60,
                    int(width * 0.25),
                ),
                3,
            ),
        )

        horizontal = cv2.morphologyEx(
            white_mask,
            cv2.MORPH_OPEN,
            kernel,
        )

        projection = (
            np.count_nonzero(
                horizontal,
                axis=1,
            )
            / float(width)
        )

        strong_rows = (
            projection > 0.10
        )

        count = int(
            np.count_nonzero(
                strong_rows
            )
        )

        score = min(
            1.0,
            count / 5.0,
        )

        return float(score)

    # ========================================================
    # Confidence
    # ========================================================

    @staticmethod
    def calculate_confidence(
        white_score: float,
        yellow_score: float,
        grid_score: float,
        row_structure_score: float,
    ) -> float:
        """
        Calculate final scoreboard confidence.

        Grid + row structure are more important than color alone.
        """

        confidence = (
            0.30 * white_score
            + 0.20 * yellow_score
            + 0.30 * grid_score
            + 0.20 * row_structure_score
        )

        return float(
            max(
                0.0,
                min(
                    1.0,
                    confidence,
                ),
            )
        )

    # ========================================================
    # Single frame
    # ========================================================

    def detect(
        self,
        frame: np.ndarray,
        frame_number: int = 0,
        timestamp_seconds: float = 0.0,
    ) -> DetectionResult:
        """Detect scoreboard in a single frame."""

        roi = self.crop_roi(frame)

        white_mask = (
            self.create_white_mask(
                roi
            )
        )

        yellow_mask = (
            self.create_yellow_mask(
                roi
            )
        )

        white_score = (
            self.calculate_white_score(
                white_mask
            )
        )

        yellow_score = (
            self.calculate_yellow_score(
                yellow_mask
            )
        )

        grid_score = (
            self.calculate_grid_score(
                roi
            )
        )

        row_structure_score = (
            self.calculate_row_structure_score(
                white_mask
            )
        )

        confidence = (
            self.calculate_confidence(
                white_score,
                yellow_score,
                grid_score,
                row_structure_score,
            )
        )

        detected = (
            confidence
            >= self.min_confidence
        )

        return DetectionResult(
            detected=detected,
            bbox=(
                self.configured_roi
                if detected
                else None
            ),
            confidence=confidence,
            white_score=white_score,
            yellow_score=yellow_score,
            grid_score=grid_score,
            row_structure_score=row_structure_score,
            frame_number=frame_number,
            timestamp_seconds=timestamp_seconds,
            method="scoreboard_structure_detection",
        )

    # ========================================================
    # Draw
    # ========================================================

    def draw_detection(
        self,
        frame: np.ndarray,
        result: DetectionResult,
    ) -> np.ndarray:
        """Draw detection result."""

        output = frame.copy()

        if result.detected:
            x1, y1, x2, y2 = (
                result.bbox.as_tuple()
            )

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3,
            )

            label = (
                f"SCOREBOARD "
                f"{result.confidence:.2f}"
            )

            cv2.putText(
                output,
                label,
                (
                    x1 + 10,
                    y1 + 30,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        else:

            label = (
                f"NO SCOREBOARD "
                f"{result.confidence:.2f}"
            )

            cv2.putText(
                output,
                label,
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        return output

    # ========================================================
    # Temporal smoothing
    # ========================================================

    @staticmethod
    def smooth_detections(
        detections: list[DetectionResult],
        window_size: int = 5,
    ) -> list[DetectionResult]:
        """
        Apply majority voting across neighboring frames.
        """

        if not detections:
            return []

        half = window_size // 2

        output = []

        for index, current in enumerate(
            detections
        ):

            start = max(
                0,
                index - half,
            )

            end = min(
                len(detections),
                index + half + 1,
            )

            window = detections[
                start:end
            ]

            positive = sum(
                item.detected
                for item in window
            )

            detected = (
                positive
                >= len(window) / 2
            )

            output.append(
                DetectionResult(
                    detected=detected,
                    bbox=(
                        current.bbox
                        if detected
                        else None
                    ),
                    confidence=current.confidence,
                    white_score=current.white_score,
                    yellow_score=current.yellow_score,
                    grid_score=current.grid_score,
                    row_structure_score=current.row_structure_score,
                    frame_number=current.frame_number,
                    timestamp_seconds=current.timestamp_seconds,
                    method="temporal_smoothed",
                )
            )

        return output

    # ========================================================
    # Summary
    # ========================================================

    @staticmethod
    def summarize(
        detections: list[DetectionResult],
    ) -> dict:
        """Return detection statistics."""

        if not detections:
            return {
                "sample_count": 0,
                "detected_count": 0,
                "detection_rate": 0.0,
                "mean_confidence": 0.0,
            }

        detected_count = sum(
            item.detected
            for item in detections
        )

        mean_confidence = (
            sum(
                item.confidence
                for item in detections
            )
            / len(detections)
        )

        return {
            "sample_count": len(
                detections
            ),
            "detected_count": detected_count,
            "detection_rate": (
                detected_count
                / len(detections)
            ),
            "mean_confidence": mean_confidence,
        }


# ============================================================
# Factory
# ============================================================


def create_scoreboard_detector(
    config_path: str | Path,
) -> ScoreboardDetector:
    """
    Build a ScoreboardDetector from the scoreboard config JSON.

    Reads ``scoreboard.roi`` (x1/y1/x2/y2) from the config file at
    ``config_path`` and uses it as the fixed, calibrated scoreboard
    region. Falls back to ScoreboardDetector.DEFAULT_ROI if the
    config file is missing or doesn't define a ROI.
    """

    config_path = Path(config_path)

    roi = ScoreboardDetector.DEFAULT_ROI

    if config_path.exists():

        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            config = json.load(file)

        roi_config = config.get(
            "scoreboard", {}
        ).get("roi")

        if roi_config:

            roi = BoundingBox(
                x1=int(roi_config["x1"]),
                y1=int(roi_config["y1"]),
                x2=int(roi_config["x2"]),
                y2=int(roi_config["y2"]),
            )

    else:

        logger.warning(
            "Scoreboard config not found at %s -- "
            "using default ROI.",
            config_path,
        )

    return ScoreboardDetector(
        configured_roi=roi,
    )