from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

import cv2

from src.video_reader import VideoReader
from src.scoreboard_detector import create_scoreboard_detector

from src.cell_ocr import (
    CellOCRProcessor,
    PaddleOCREngine,
)

from src.temporal_aggregator import (
    OCRObservation,
    TemporalAggregator,
)


# ============================================================
# Logging
# ============================================================

logger = logging.getLogger("bowling_pipeline")


def configure_logging(verbose: bool = False) -> None:
    """Configure application logging."""

    level = (
        logging.DEBUG
        if verbose
        else logging.INFO
    )

    logging.basicConfig(
        level=level,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )


# ============================================================
# CLI
# ============================================================

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "End-to-end Bowling Scoreboard "
            "Video OCR Pipeline"
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input MP4/video file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output directory.",
    )

    parser.add_argument(
        "--config",
        default="config/scoreboard_config.json",
        help=(
            "Path to scoreboard ROI/OCR "
            "configuration JSON."
        ),
    )

    parser.add_argument(
        "--sample-fps",
        type=float,
        default=5.0,
        help=(
            "Frame sampling rate. "
            "Default: 5 FPS."
        ),
    )

    parser.add_argument(
        "--ocr-engine",
        choices=["paddle"],
        default="paddle",
        help="OCR engine to use.",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Save intermediate debugging "
            "images."
        ),
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )

    return parser.parse_args()


# ============================================================
# OCR Engine Factory
# ============================================================

def create_ocr_engine(
    engine_name: str,
):
    """Create configured OCR engine."""

    engine_name = engine_name.lower().strip()

    if engine_name == "paddle":
        return PaddleOCREngine()

    raise ValueError(
        f"Unsupported OCR engine: {engine_name}"
    )


# ============================================================
# Output Directories
# ============================================================

def create_output_directories(
    output_dir: Path,
) -> dict[str, Path]:
    """Create pipeline output directories."""

    directories = {
        "root": output_dir,
        "debug": output_dir / "debug",
        "ocr": output_dir / "ocr",
        "temporal": output_dir / "temporal",
        "video": output_dir / "video",
    }

    for path in directories.values():
        path.mkdir(
            parents=True,
            exist_ok=True,
        )

    return directories


# ============================================================
# Save JSON
# ============================================================

def save_json(
    data: Any,
    path: Path,
) -> None:
    """Save JSON data safely."""

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# Save CSV
# ============================================================

def save_final_csv(
    results: dict[str, Any],
    path: Path,
) -> None:
    """Save final scoreboard results as CSV."""

    rows = []

    for field_name, data in results.items():

        rows.append(
            {
                "field_name": field_name,
                "value": data.get(
                    "value",
                    "",
                ),
                "frame_number": data.get(
                    "frame_number",
                    "",
                ),
                "timestamp_seconds": data.get(
                    "timestamp_seconds",
                    "",
                ),
                "confidence": data.get(
                    "confidence",
                    "",
                ),
            }
        )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "field_name",
                "value",
                "frame_number",
                "timestamp_seconds",
                "confidence",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Annotated Frame
# ============================================================

def annotate_frame(
    frame,
    detection_result,
    stable_results: dict[str, Any],
):
    """Draw scoreboard detection and stable values."""

    annotated = frame.copy()

    # --------------------------------------------------------
    # Draw scoreboard ROI
    # --------------------------------------------------------

    if (
        detection_result is not None
        and detection_result.detected
    ):

        bbox = detection_result.bbox

        x1 = bbox.x1
        y1 = bbox.y1
        x2 = bbox.x2
        y2 = bbox.y2

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            "SCOREBOARD",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    # --------------------------------------------------------
    # Stable scoreboard values
    # --------------------------------------------------------

    y = 30

    for field_name, data in stable_results.items():

        value = str(
            data.get(
                "value",
                "",
            )
        )

        text = (
            f"{field_name}: {value}"
        )

        cv2.putText(
            annotated,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        y += 22

    return annotated


# ============================================================
# Debug Images
# ============================================================

def save_debug_image(
    image,
    path: Path,
) -> None:
    """Save debugging image."""

    try:

        success = cv2.imwrite(
            str(path),
            image,
        )

        if not success:
            logger.warning(
                "Failed to save debug image: %s",
                path,
            )

    except Exception as exc:

        logger.warning(
            "Debug image save failed: %s",
            exc,
        )


# ============================================================
# Main Pipeline
# ============================================================

def main() -> int:
    """Run complete bowling scoreboard pipeline."""

    args = parse_arguments()

    configure_logging(
        verbose=args.verbose
    )

    input_path = Path(
        args.input
    )

    output_dir = Path(
        args.output
    )

    config_path = Path(
        args.config
    )

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    if not input_path.exists():

        logger.error(
            "Input video does not exist: %s",
            input_path,
        )

        return 1

    if not config_path.exists():

        logger.error(
            "Configuration file does not exist: %s",
            config_path,
        )

        return 1

    if args.sample_fps <= 0:

        logger.error(
            "sample-fps must be greater than 0."
        )

        return 1

    directories = (
        create_output_directories(
            output_dir
        )
    )

    logger.info(
        "Input video : %s",
        input_path,
    )

    logger.info(
        "Output dir  : %s",
        output_dir,
    )

    logger.info(
        "Config      : %s",
        config_path,
    )

    logger.info(
        "Sample FPS  : %.2f",
        args.sample_fps,
    )

    logger.info(
        "OCR engine  : %s",
        args.ocr_engine,
    )

    # ========================================================
    # 1. Scoreboard Detector
    # ========================================================

    try:

        logger.info(
            "Initializing scoreboard detector..."
        )

        detector = (
            create_scoreboard_detector(
                str(config_path)
            )
        )

        logger.info(
            "Scoreboard detector initialized."
        )

    except Exception as exc:

        logger.exception(
            "Failed to initialize detector: %s",
            exc,
        )

        return 1

    # ========================================================
    # 2. OCR Engine
    # ========================================================

    try:

        logger.info(
            "Initializing OCR engine..."
        )

        ocr_engine = create_ocr_engine(
            args.ocr_engine
        )

        cell_ocr = CellOCRProcessor(
            config_path=config_path,
            ocr_engine=ocr_engine,
        )

        logger.info(
            "OCR engine initialized."
        )

    except Exception as exc:

        logger.exception(
            "Failed to initialize OCR: %s",
            exc,
        )

        return 1

    # ========================================================
    # 3. Temporal Aggregator
    # ========================================================

    try:

        aggregator = TemporalAggregator(
        min_confidence=0.50,
        stability_window=3,
        required_vote_ratio=0.60,
)

        logger.info(
            "Temporal aggregator initialized."
        )

    except Exception as exc:

        logger.exception(
            "Failed to initialize temporal "
            "aggregator: %s",
            exc,
        )

        return 1

    # ========================================================
    # 4. Video
    # ========================================================

    writer = None

    processed_frames = 0
    scoreboard_frames = 0
    ocr_frames = 0

    try:

        with VideoReader(
            video_path=str(input_path),
            sample_fps=args.sample_fps,
        ) as reader:

            metadata = reader.metadata

            logger.info(
                "Video loaded | "
                "resolution=%dx%d | "
                "fps=%.2f | "
                "frames=%d | "
                "duration=%.2fs",
                metadata.width,
                metadata.height,
                metadata.fps,
                metadata.frame_count,
                metadata.duration_seconds,
            )

            # ------------------------------------------------
            # Annotated output video
            # ------------------------------------------------

            annotated_video_path = (
                directories["video"]
                / "annotated_output.mp4"
            )

            writer = cv2.VideoWriter(
                str(annotated_video_path),
                cv2.VideoWriter_fourcc(
                    *"mp4v"
                ),
                args.sample_fps,
                (
                    metadata.width,
                    metadata.height,
                ),
            )

            if not writer.isOpened():

                logger.warning(
                    "Could not initialize "
                    "annotated video writer."
                )

                writer = None

            # ------------------------------------------------
            # Processing loop
            # ------------------------------------------------

            for sampled in reader:

                processed_frames += 1

                logger.info(
                    "Processing frame "
                    "%d | %.2fs",
                    sampled.frame_number,
                    sampled.timestamp_seconds,
                )

                detection_result = None

                # =================================================
                # 5. Scoreboard Visibility / ROI Detection
                # =================================================

                try:

                    detection_result = (
                        detector.detect(
                            sampled.frame
                        )
                    )

                except Exception as exc:

                    logger.warning(
                        "Scoreboard detection failed | "
                        "frame=%d | error=%s",
                        sampled.frame_number,
                        exc,
                    )

                    if writer is not None:

                        writer.write(
                            sampled.frame
                        )

                    continue

                # =================================================
                # 6. Visibility Check
                # =================================================

                if not detection_result.detected:

                    logger.debug(
                        "Scoreboard not visible | "
                        "frame=%d",
                        sampled.frame_number,
                    )

                    if writer is not None:

                        writer.write(
                            sampled.frame
                        )

                    continue

                scoreboard_frames += 1

                logger.info(
                    "Scoreboard visible | "
                    "frame=%d | ROI=%s",
                    sampled.frame_number,
                    detection_result.bbox.as_tuple(),
                )

                # =================================================
                # 7. Debug scoreboard crop
                #
                # Cell coordinates in src/scoreboard_cells.py are
                # calibrated against the *full* original frame, so
                # OCR below runs on sampled.frame directly. This ROI
                # crop is only for the debug/annotated visuals.
                # =================================================

                if args.debug:

                    debug_path = (
                        directories["debug"]
                        / (
                            f"scoreboard_"
                            f"{sampled.frame_number}.png"
                        )
                    )

                    save_debug_image(
                        detector.crop_roi(sampled.frame),
                        debug_path,
                    )

                # =================================================
                # 8. Cell OCR
                # =================================================

                try:

                    ocr_results = cell_ocr.process(
                        frame=sampled.frame,
                        frame_number=(
                            sampled.frame_number
                        ),
                        timestamp_seconds=(
                            sampled.timestamp_seconds
                        ),
                    )

                    ocr_frames += 1

                except Exception as exc:

                    logger.exception(
                        "OCR failed for frame=%d: %s",
                        sampled.frame_number,
                        exc,
                    )

                    if writer is not None:

                        writer.write(
                            sampled.frame
                        )

                    continue

                # =================================================
                # 9. Save per-frame OCR JSON
                # =================================================

                frame_json_path = (
                    directories["ocr"]
                    / (
                        f"ocr_frame_"
                        f"{sampled.frame_number}.json"
                    )
                )

                try:

                    save_json(
                        [
                            item.to_dict()
                            for item in ocr_results
                        ],
                        frame_json_path,
                    )

                except Exception as exc:

                    logger.warning(
                        "Failed to save frame OCR JSON: %s",
                        exc,
                    )

                # =================================================
                # 10. Temporal Aggregation
                # =================================================

                for item in ocr_results:

                    observation = OCRObservation(
                    field_name=item.name,
                    field_type=item.field_type,
                    raw_text=item.raw_text,
                    normalized_text=item.text,
                    confidence=item.confidence,
                    frame_number=sampled.frame_number,
                    timestamp_seconds=sampled.timestamp_seconds,
                    validation_status=(
                        "VALID" if item.valid else "INVALID"
                    ),
                )

                    try:

                        aggregator.add_observation(
                            observation
                        )

                    except Exception as exc:

                        logger.warning(
                            "Temporal aggregation failed | "
                            "field=%s | "
                            "frame=%d | "
                            "error=%s",
                            item.name,
                            sampled.frame_number,
                            exc,
                        )

                # =================================================
                # 11. Current stable results
                # =================================================

                stable_results = aggregator.get_current_stable_dict()

                # =================================================
                # 12. Annotated video
                # =================================================

                if writer is not None:

                    annotated = annotate_frame(
                        sampled.frame,
                        detection_result,
                        stable_results,
                    )

                    writer.write(
                        annotated
                    )

                # =================================================
                # 13. Progress
                # =================================================

                total_frames = max(
                    1,
                    metadata.frame_count,
                )

                progress = (
                    processed_frames
                    / total_frames
                ) * 100.0

                logger.info(
                    "Progress: %.1f%% | "
                    "processed=%d | "
                    "scoreboard=%d | "
                    "ocr=%d",
                    progress,
                    processed_frames,
                    scoreboard_frames,
                    ocr_frames,
                )

    except KeyboardInterrupt:

        logger.warning(
            "Pipeline interrupted by user."
        )

        return 130

    except Exception as exc:

        logger.exception(
            "Unexpected pipeline error: %s",
            exc,
        )

        return 1

    finally:

        if writer is not None:

            writer.release()

    # ========================================================
    # 14. Final Results
    # ========================================================

    final_results = aggregator.get_current_stable_dict()

    logger.info(
        "Final stable results generated."
    )

    # ========================================================
    # 15. Final JSON
    # ========================================================

    final_json_path = (
        directories["temporal"]
        / "final_scoreboard.json"
    )

    try:

        save_json(
            final_results,
            final_json_path,
        )

        logger.info(
            "Final JSON saved: %s",
            final_json_path,
        )

    except Exception as exc:

        logger.exception(
            "Failed to save final JSON: %s",
            exc,
        )

        return 1

    # ========================================================
    # 16. Final CSV
    # ========================================================

    final_csv_path = (
        directories["temporal"]
        / "final_scoreboard.csv"
    )

    try:

        save_final_csv(
            final_results,
            final_csv_path,
        )

        logger.info(
            "Final CSV saved: %s",
            final_csv_path,
        )

    except Exception as exc:

        logger.exception(
            "Failed to save final CSV: %s",
            exc,
        )

        return 1

    # ========================================================
    # 17. Summary
    # ========================================================

    print()
    print("=" * 70)
    print("BOWLING SCOREBOARD PIPELINE COMPLETED")
    print("=" * 70)

    print(
        f"Input video       : {input_path}"
    )

    print(
        f"Processed frames  : {processed_frames}"
    )

    print(
        f"Scoreboard frames : {scoreboard_frames}"
    )

    print(
        f"OCR frames        : {ocr_frames}"
    )

    print(
        f"Final JSON        : {final_json_path}"
    )

    print(
        f"Final CSV         : {final_csv_path}"
    )

    print(
        f"Annotated video   : "
        f"{directories['video'] / 'annotated_output.mp4'}"
    )

    print()
    print("FINAL SCOREBOARD")
    print("-" * 70)

    for field_name, data in final_results.items():

        print(
            f"{field_name:30s} | "
            f"{data.get('value', '')}"
        )

    print("=" * 70)

    return 0


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    sys.exit(main())