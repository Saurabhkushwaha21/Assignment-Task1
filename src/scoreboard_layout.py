"""
Scoreboard layout analysis.

Detects horizontal and vertical boundaries inside the
fixed scoreboard ROI.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Cell:
    """Scoreboard cell."""

    row: int
    column: int

    x1: int
    y1: int
    x2: int
    y2: int


class ScoreboardLayout:
    """Analyse scoreboard grid structure."""

    def __init__(
        self,
        threshold: int = 170,
    ) -> None:

        self.threshold = threshold

    def preprocess(
        self,
        roi: np.ndarray,
    ) -> np.ndarray:
        """Create binary image for grid detection."""

        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY,
        )

        _, binary = cv2.threshold(
            gray,
            self.threshold,
            255,
            cv2.THRESH_BINARY,
        )

        return binary

    def detect_vertical_lines(
        self,
        roi: np.ndarray,
    ) -> np.ndarray:
        """Detect vertical scoreboard lines."""

        binary = self.preprocess(
            roi
        )

        height, width = binary.shape

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                3,
                max(
                    10,
                    int(height * 0.15),
                ),
            ),
        )

        lines = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
        )

        return lines

    def detect_horizontal_lines(
        self,
        roi: np.ndarray,
    ) -> np.ndarray:
        """Detect horizontal scoreboard lines."""

        binary = self.preprocess(
            roi
        )

        height, width = binary.shape

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(
                    20,
                    int(width * 0.08),
                ),
                3,
            ),
        )

        lines = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
        )

        return lines

    @staticmethod
    def projection_peaks(
        image: np.ndarray,
        axis: int,
        minimum_ratio: float = 0.15,
    ) -> list[int]:
        """Find strong projection positions."""

        if axis == 0:
            projection = np.count_nonzero(
                image,
                axis=0,
            )

            denominator = image.shape[0]

        else:
            projection = np.count_nonzero(
                image,
                axis=1,
            )

            denominator = image.shape[1]

        ratios = (
            projection
            / float(denominator)
        )

        positions = np.where(
            ratios >= minimum_ratio
        )[0]

        return positions.tolist()

    @staticmethod
    def group_positions(
        positions: list[int],
        gap: int = 8,
    ) -> list[int]:
        """Group neighboring line positions."""

        if not positions:
            return []

        groups = [
            [positions[0]]
        ]

        for position in positions[1:]:

            if (
                position
                - groups[-1][-1]
                <= gap
            ):
                groups[-1].append(
                    position
                )

            else:
                groups.append(
                    [position]
                )

        return [
            int(
                sum(group)
                / len(group)
            )
            for group in groups
        ]

    def analyse(
        self,
        roi: np.ndarray,
    ) -> dict:
        """Analyse scoreboard grid."""

        vertical = (
            self.detect_vertical_lines(
                roi
            )
        )

        horizontal = (
            self.detect_horizontal_lines(
                roi
            )
        )

        vertical_positions = (
            self.projection_peaks(
                vertical,
                axis=0,
            )
        )

        horizontal_positions = (
            self.projection_peaks(
                horizontal,
                axis=1,
            )
        )

        vertical_positions = (
            self.group_positions(
                vertical_positions
            )
        )

        horizontal_positions = (
            self.group_positions(
                horizontal_positions
            )
        )

        return {
            "vertical_lines":
                vertical_positions,
            "horizontal_lines":
                horizontal_positions,
        }