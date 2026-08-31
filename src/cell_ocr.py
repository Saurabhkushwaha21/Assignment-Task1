"""
Cell-level OCR for the bowling scoreboard.

This module is the glue between two pieces that already existed in
this project:

    * src/scoreboard_cells.py  -- fixed, calibrated cell coordinates
      for the supplied bowling_scoreboard.mp4 (player rows x frame
      columns 1-10). These coordinates are exactly as calibrated
      against the source video and are not recomputed here.

    * src/score_recognizer.py  -- template-matching recognizer for
      the scoreboard's small, fixed character set (0-9, X, /, -).

For every sampled frame, CellOCRProcessor walks all four player rows
and all ten frame columns, reads each score cell with the template
recognizer, and reads each player-name cell with Tesseract. Results
come back as a flat list of CellOCRResult, one per scoreboard field,
which is exactly what main.py's temporal aggregation step consumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.scoreboard_cells import (
    MARGIN_X,
    MARGIN_Y,
    PLAYER_NAMES,
    PLAYER_ROWS,
    VERTICAL_LINES,
    ScoreboardCellExtractor,
)
from src.score_recognizer import ScoreRecognizer


# ============================================================
# Result
# ============================================================


@dataclass
class CellOCRResult:
    """OCR result for a single scoreboard field on a single frame."""

    name: str
    field_type: str
    raw_text: str
    text: str
    confidence: float
    valid: bool
    frame_number: int
    timestamp_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-friendly dictionary."""

        return {
            "name": self.name,
            "field_type": self.field_type,
            "raw_text": self.raw_text,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "valid": self.valid,
            "frame_number": self.frame_number,
            "timestamp_seconds": round(self.timestamp_seconds, 3),
        }


# ============================================================
# Player-name column
#
# Reuses the same calibrated vertical/horizontal boundaries as the
# score cells: everything between VERTICAL_LINES[0] and
# VERTICAL_LINES[1] on a player row is that player's name cell.
# ============================================================


def _get_name_cell_coordinates(
    player_row: int,
) -> tuple[int, int, int, int]:
    """Return calibrated (x1, y1, x2, y2) for a player-name cell."""

    if player_row not in PLAYER_ROWS:
        raise ValueError(f"Invalid player row: {player_row}.")

    x1 = VERTICAL_LINES[0] + MARGIN_X
    x2 = VERTICAL_LINES[1] - MARGIN_X

    y1, y2 = PLAYER_ROWS[player_row]

    y1 += MARGIN_Y
    y2 -= MARGIN_Y

    return x1, y1, x2, y2


# ============================================================
# Text engine (player names)
# ============================================================


class PaddleOCREngine:
    """
    Text-recognition engine for the player-name column.

    The name is kept for CLI/API compatibility with the pipeline's
    ``--ocr-engine`` option. Under the hood this uses Tesseract via
    pytesseract, since that's the OCR dependency already pinned in
    requirements.txt. Swap the implementation here if PaddleOCR or
    EasyOCR is available in your environment instead -- the rest of
    the pipeline only depends on the ``read_text`` interface below.
    """

    def __init__(self) -> None:

        try:
            import pytesseract

        except ImportError as exc:

            raise ImportError(
                "pytesseract is required for player-name OCR. "
                "Install it with `pip install pytesseract` and make "
                "sure the Tesseract binary is installed and on your "
                "PATH (see README.md)."
            ) from exc

        self._pytesseract = pytesseract

    def read_text(
        self,
        image: np.ndarray,
    ) -> tuple[str, float]:
        """Return (text, confidence in [0, 1]) for a name-cell crop."""

        if image is None or image.size == 0:
            return "", 0.0

        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image
        )

        gray = cv2.resize(
            gray,
            None,
            fx=3.0,
            fy=3.0,
            interpolation=cv2.INTER_CUBIC,
        )

        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        data = self._pytesseract.image_to_data(
            binary,
            config="--psm 7",
            output_type=self._pytesseract.Output.DICT,
        )

        words: list[str] = []
        confidences: list[float] = []

        for text, conf in zip(
            data.get("text", []),
            data.get("conf", []),
        ):

            text = text.strip()

            if not text:
                continue

            try:
                conf_value = float(conf)
            except (TypeError, ValueError):
                continue

            if conf_value < 0:
                continue

            words.append(text)
            confidences.append(conf_value)

        if not words:
            return "", 0.0

        combined_text = " ".join(words)
        average_confidence = (
            sum(confidences) / len(confidences) / 100.0
        )

        return combined_text, average_confidence


# ============================================================
# Cell OCR processor
# ============================================================


class CellOCRProcessor:
    """
    Read every calibrated scoreboard cell on a single video frame.

    Parameters
    ----------
    config_path:
        Path to config/scoreboard_config.json. Kept for CLI/API
        compatibility -- the calibrated cell geometry itself lives
        in src/scoreboard_cells.py, per the fixed coordinates the
        project was built and tuned against.
    ocr_engine:
        Text engine used for the player-name column.
    template_dir:
        Directory of labelled digit/symbol templates produced by
        scripts/build_digit_templates.py. If this directory is
        empty (templates haven't been built yet), score cells are
        still processed but come back as low-confidence "?" reads.
    min_score_confidence:
        Template-match score below which a score cell is marked
        invalid.
    """

    def __init__(
        self,
        config_path: str | Path,
        ocr_engine: PaddleOCREngine | None = None,
        template_dir: str | Path = "data/templates",
        min_score_confidence: float = 0.45,
    ) -> None:

        self.config_path = Path(config_path)
        self.ocr_engine = ocr_engine or PaddleOCREngine()
        self.cell_extractor = ScoreboardCellExtractor()
        self.score_recognizer = ScoreRecognizer(
            template_dir=template_dir
        )
        self.min_score_confidence = min_score_confidence

    # ========================================================
    # Public API
    # ========================================================

    def process(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp_seconds: float,
    ) -> list[CellOCRResult]:
        """
        Read every scoreboard field for one video frame.

        ``frame`` must be the *full, original* video frame (not a
        pre-cropped ROI) -- the calibrated cell coordinates in
        scoreboard_cells.py are defined in original-frame space.
        """

        if frame is None or frame.size == 0:
            raise ValueError(
                "CellOCRProcessor.process() received an empty frame."
            )

        results: list[CellOCRResult] = []

        for player_row, player_name in PLAYER_NAMES.items():

            results.append(
                self._read_name_field(
                    frame,
                    player_row,
                    player_name,
                    frame_number,
                    timestamp_seconds,
                )
            )

            for column in range(1, 11):

                results.append(
                    self._read_score_field(
                        frame,
                        player_row,
                        player_name,
                        column,
                        frame_number,
                        timestamp_seconds,
                    )
                )

        return results

    # ========================================================
    # Score cells (0-9, X, /, -)
    # ========================================================

    def _read_score_field(
        self,
        frame: np.ndarray,
        player_row: int,
        player_name: str,
        column: int,
        frame_number: int,
        timestamp_seconds: float,
    ) -> CellOCRResult:

        field_name = f"player_{player_name}_frame_{column}"

        try:

            cell = self.cell_extractor.extract_frame_cell(
                frame,
                player_row,
                column,
            )

        except ValueError:

            return CellOCRResult(
                name=field_name,
                field_type="score",
                raw_text="",
                text="",
                confidence=0.0,
                valid=False,
                frame_number=frame_number,
                timestamp_seconds=timestamp_seconds,
            )

        prediction = self.score_recognizer.recognize(cell.image)

        is_valid = (
            prediction.character != "?"
            and prediction.confidence >= self.min_score_confidence
        )

        return CellOCRResult(
            name=field_name,
            field_type="score",
            raw_text=prediction.character,
            text=prediction.character,
            confidence=prediction.confidence,
            valid=is_valid,
            frame_number=frame_number,
            timestamp_seconds=timestamp_seconds,
        )

    # ========================================================
    # Player-name cells
    # ========================================================

    def _read_name_field(
        self,
        frame: np.ndarray,
        player_row: int,
        player_name: str,
        frame_number: int,
        timestamp_seconds: float,
    ) -> CellOCRResult:

        field_name = f"player_{player_name}_name"

        x1, y1, x2, y2 = _get_name_cell_coordinates(player_row)

        height, width = frame.shape[:2]

        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:

            return CellOCRResult(
                name=field_name,
                field_type="name",
                raw_text="",
                text="",
                confidence=0.0,
                valid=False,
                frame_number=frame_number,
                timestamp_seconds=timestamp_seconds,
            )

        crop = frame[y1:y2, x1:x2]

        text, confidence = self.ocr_engine.read_text(crop)

        return CellOCRResult(
            name=field_name,
            field_type="name",
            raw_text=text,
            text=text.strip(),
            confidence=confidence,
            valid=bool(text.strip()),
            frame_number=frame_number,
            timestamp_seconds=timestamp_seconds,
        )
