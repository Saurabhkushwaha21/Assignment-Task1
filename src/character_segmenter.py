"""
Character segmentation for bowling scoreboard cells.

The input cell coordinates are already calibrated and verified.
This module only isolates the visible score/character region
inside an extracted cell.
"""

from __future__ import annotations

import cv2
import numpy as np


class CharacterSegmenter:
    """Segment score characters from a scoreboard cell."""

    @staticmethod
    def clean_gray(cell: np.ndarray) -> np.ndarray:
        """
        Convert cell to grayscale and lightly denoise it.
        """

        if cell is None or cell.size == 0:
            raise ValueError("Empty scoreboard cell.")

        if len(cell.shape) == 3:
            gray = cv2.cvtColor(
                cell,
                cv2.COLOR_BGR2GRAY,
            )
        else:
            gray = cell.copy()

        # Very light blur only.
        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0,
        )

        return gray

    @staticmethod
    def threshold(gray: np.ndarray) -> np.ndarray:
        """
        Create a binary image using OTSU.

        This is intentionally kept simple.
        We will inspect the result before making
        the segmentation more aggressive.
        """

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        return binary

    @staticmethod
    def remove_small_noise(
        binary: np.ndarray,
    ) -> np.ndarray:
        """
        Remove tiny isolated noise using morphology.
        """

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (2, 2),
        )

        cleaned = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
            iterations=1,
        )

        return cleaned

    @staticmethod
    def crop_content(
        binary: np.ndarray,
    ) -> np.ndarray:
        """
        Crop around the visible foreground content.

        If no suitable contour is found, the original
        binary image is returned.
        """

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            return binary

        height, width = binary.shape[:2]

        candidates = []

        for contour in contours:

            x, y, w, h = cv2.boundingRect(
                contour
            )

            area = w * h

            # Ignore extremely tiny regions.
            if area < 20:
                continue

            # Ignore objects touching almost the entire image.
            if w > width * 0.95 and h > height * 0.95:
                continue

            candidates.append(
                (x, y, w, h, area)
            )

        if not candidates:
            return binary

        # Take the union of useful contours.
        x1 = min(
            item[0]
            for item in candidates
        )

        y1 = min(
            item[1]
            for item in candidates
        )

        x2 = max(
            item[0] + item[2]
            for item in candidates
        )

        y2 = max(
            item[1] + item[3]
            for item in candidates
        )

        # Small padding.
        padding = 3

        x1 = max(
            0,
            x1 - padding,
        )

        y1 = max(
            0,
            y1 - padding,
        )

        x2 = min(
            width,
            x2 + padding,
        )

        y2 = min(
            height,
            y2 + padding,
        )

        return binary[y1:y2, x1:x2]

    @classmethod
    def segment(
        cls,
        cell: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """
        Generate segmentation stages.

        Returns
        -------
        dict
            Images for visual inspection.
        """

        gray = cls.clean_gray(
            cell
        )

        binary = cls.threshold(
            gray
        )

        cleaned = cls.remove_small_noise(
            binary
        )

        content = cls.crop_content(
            cleaned
        )

        return {
            "01_gray": gray,
            "02_binary": binary,
            "03_cleaned": cleaned,
            "04_content": content,
        }