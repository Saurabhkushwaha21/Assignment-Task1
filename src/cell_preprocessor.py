"""
Scoreboard cell preprocessing.

Creates multiple preprocessing variants for OCR.
The original and grayscale images are preserved because
they were verified to have correct cell coordinates.
"""

from __future__ import annotations

import cv2
import numpy as np


class CellPreprocessor:
    """Generate OCR-friendly versions of scoreboard cells."""

    @staticmethod
    def original(cell: np.ndarray) -> np.ndarray:
        """Return original cell unchanged."""
        return cell.copy()

    @staticmethod
    def grayscale(cell: np.ndarray) -> np.ndarray:
        """Convert cell to grayscale."""
        return cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def upscale(gray: np.ndarray) -> np.ndarray:
        """Upscale small scoreboard characters."""
        return cv2.resize(
            gray,
            None,
            fx=4.0,
            fy=4.0,
            interpolation=cv2.INTER_CUBIC,
        )

    @staticmethod
    def contrast(gray: np.ndarray) -> np.ndarray:
        """Improve local contrast using CLAHE."""
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        return clahe.apply(gray)

    @staticmethod
    def otsu(gray: np.ndarray) -> np.ndarray:
        """Apply OTSU binary threshold."""
        _, result = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        return result

    @staticmethod
    def otsu_inverse(gray: np.ndarray) -> np.ndarray:
        """Apply inverted OTSU threshold."""
        _, result = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )

        return result

    @staticmethod
    def adaptive(gray: np.ndarray) -> np.ndarray:
        """Apply adaptive thresholding."""
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            5,
        )

    @classmethod
    def generate(cls, cell: np.ndarray) -> dict[str, np.ndarray]:
        """
        Generate all preprocessing variants.

        Returns
        -------
        dict
            Mapping of preprocessing name to image.
        """

        if cell is None or cell.size == 0:
            raise ValueError("Empty scoreboard cell.")

        gray = cls.grayscale(cell)

        gray_upscaled = cls.upscale(gray)

        contrast = cls.contrast(gray_upscaled)

        return {
            "01_original": cls.original(cell),
            "02_grey": gray_upscaled,
            "03_contrast": contrast,
            "04_otsu": cls.otsu(contrast),
            "05_otsu_inverse": cls.otsu_inverse(contrast),
            "06_adaptive": cls.adaptive(contrast),
        }