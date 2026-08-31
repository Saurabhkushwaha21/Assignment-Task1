"""
Image preprocessing utilities for scoreboard OCR.

Different scoreboard fields require different preprocessing strategies.

Supported field types:
    - text
    - numeric
    - symbol
"""

from __future__ import annotations

import cv2
import numpy as np


class ImagePreprocessor:
    """Collection of preprocessing operations for OCR."""

    # =========================================================
    # Basic validation
    # =========================================================

    @staticmethod
    def validate(image: np.ndarray) -> None:
        """Validate input image."""

        if image is None:
            raise ValueError(
                "Input image cannot be None."
            )

        if image.size == 0:
            raise ValueError(
                "Input image cannot be empty."
            )

    # =========================================================
    # Grayscale
    # =========================================================

    @staticmethod
    def grayscale(
        image: np.ndarray,
    ) -> np.ndarray:
        """Convert image to grayscale."""

        ImagePreprocessor.validate(image)

        if len(image.shape) == 2:
            return image.copy()

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

    # =========================================================
    # Resize
    # =========================================================

    @staticmethod
    def upscale(
        image: np.ndarray,
        scale: float = 3.0,
    ) -> np.ndarray:
        """
        Upscale image for OCR.

        Small scoreboard characters benefit significantly from
        enlargement before OCR.
        """

        ImagePreprocessor.validate(image)

        if scale <= 0:
            raise ValueError(
                "Scale must be greater than zero."
            )

        height, width = image.shape[:2]

        new_width = max(
            1,
            int(width * scale),
        )

        new_height = max(
            1,
            int(height * scale),
        )

        return cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC,
        )

    # =========================================================
    # Denoising
    # =========================================================

    @staticmethod
    def denoise(
        image: np.ndarray,
    ) -> np.ndarray:
        """Apply light denoising."""

        ImagePreprocessor.validate(image)

        return cv2.GaussianBlur(
            image,
            (3, 3),
            0,
        )

    # =========================================================
    # Contrast
    # =========================================================

    @staticmethod
    def enhance_contrast(
        image: np.ndarray,
    ) -> np.ndarray:
        """Enhance local contrast using CLAHE."""

        ImagePreprocessor.validate(image)

        gray = ImagePreprocessor.grayscale(
            image
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        return clahe.apply(gray)

    # =========================================================
    # Threshold
    # =========================================================

    @staticmethod
    def adaptive_threshold(
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Apply adaptive thresholding.

        Useful when illumination differs across scoreboard cells.
        """

        ImagePreprocessor.validate(image)

        gray = ImagePreprocessor.grayscale(
            image
        )

        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )

    # =========================================================
    # OTSU
    # =========================================================

    @staticmethod
    def otsu_threshold(
        image: np.ndarray,
    ) -> np.ndarray:
        """Apply Otsu thresholding."""

        ImagePreprocessor.validate(image)

        gray = ImagePreprocessor.grayscale(
            image
        )

        _, thresholded = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU,
        )

        return thresholded

    # =========================================================
    # Sharpen
    # =========================================================

    @staticmethod
    def sharpen(
        image: np.ndarray,
    ) -> np.ndarray:
        """Sharpen characters before OCR."""

        ImagePreprocessor.validate(image)

        kernel = np.array(
            [
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0],
            ],
            dtype=np.float32,
        )

        return cv2.filter2D(
            image,
            -1,
            kernel,
        )

    # =========================================================
    # Padding
    # =========================================================

    @staticmethod
    def add_padding(
        image: np.ndarray,
        padding: int = 8,
    ) -> np.ndarray:
        """Add white padding around an OCR crop."""

        ImagePreprocessor.validate(image)

        if padding < 0:
            raise ValueError(
                "Padding cannot be negative."
            )

        return cv2.copyMakeBorder(
            image,
            padding,
            padding,
            padding,
            padding,
            cv2.BORDER_CONSTANT,
            value=255,
        )

    # =========================================================
    # Text preprocessing
    # =========================================================

    @staticmethod
    def for_text(
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Preprocess player-name/text cells.

        Text should retain as much character information as possible,
        so aggressive thresholding is avoided.
        """

        gray = ImagePreprocessor.grayscale(
            image
        )

        enlarged = ImagePreprocessor.upscale(
            gray,
            scale=3.0,
        )

        contrast = (
            ImagePreprocessor.enhance_contrast(
                enlarged
            )
        )

        sharpened = (
            ImagePreprocessor.sharpen(
                contrast
            )
        )

        return ImagePreprocessor.add_padding(
            sharpened,
            padding=10,
        )

    # =========================================================
    # Numeric preprocessing
    # =========================================================

    @staticmethod
    def for_numeric(
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Preprocess numeric cells.

        Intended for:
            - frame scores
            - total scores
        """

        gray = ImagePreprocessor.grayscale(
            image
        )

        enlarged = ImagePreprocessor.upscale(
            gray,
            scale=4.0,
        )

        contrast = (
            ImagePreprocessor.enhance_contrast(
                enlarged
            )
        )

        sharpened = (
            ImagePreprocessor.sharpen(
                contrast
            )
        )

        return ImagePreprocessor.add_padding(
            sharpened,
            padding=8,
        )

    # =========================================================
    # Symbol preprocessing
    # =========================================================

    @staticmethod
    def for_symbol(
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Preprocess bowling symbols.

        Supported symbols include:
            X
            /
            -
            *
        """

        gray = ImagePreprocessor.grayscale(
            image
        )

        enlarged = ImagePreprocessor.upscale(
            gray,
            scale=4.0,
        )

        contrast = (
            ImagePreprocessor.enhance_contrast(
                enlarged
            )
        )

        thresholded = (
            ImagePreprocessor.adaptive_threshold(
                contrast
            )
        )

        return ImagePreprocessor.add_padding(
            thresholded,
            padding=8,
        )

    # =========================================================
    # Generic interface
    # =========================================================

    @staticmethod
    def process(
        image: np.ndarray,
        field_type: str,
    ) -> np.ndarray:
        """
        Select preprocessing strategy based on field type.
        """

        field_type = field_type.lower().strip()

        if field_type == "text":
            return ImagePreprocessor.for_text(
                image
            )

        if field_type == "numeric":
            return ImagePreprocessor.for_numeric(
                image
            )

        if field_type == "symbol":
            return ImagePreprocessor.for_symbol(
                image
            )

        raise ValueError(
            f"Unsupported field type: {field_type}"
        )


def preprocess_for_ocr(
    image: np.ndarray,
    method: str,
) -> np.ndarray:
    """
    Backward-compatible helper used by the OCR pipeline.
    """

    method = method.lower().strip()

    if method in {
        "text",
        "numeric",
        "symbol",
    }:
        return ImagePreprocessor.process(
            image,
            method,
        )

    if method == "grayscale":
        return ImagePreprocessor.grayscale(
            image
        )

    if method == "threshold":
        return ImagePreprocessor.adaptive_threshold(
            image
        )

    if method == "otsu":
        return ImagePreprocessor.otsu_threshold(
            image
        )

    if method == "sharpen":
        return ImagePreprocessor.sharpen(
            image
        )

    raise ValueError(
        f"Unknown preprocessing method: {method}"
    )