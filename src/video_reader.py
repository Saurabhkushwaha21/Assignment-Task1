"""
Video reader utilities for the bowling scoreboard CV pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class SampledFrame:
    """One frame pulled from the video during sampled iteration."""

    frame_number: int
    timestamp_seconds: float
    frame: np.ndarray


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata of an input video."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float

    @property
    def resolution(self) -> str:
        """Return video resolution as WIDTHxHEIGHT."""
        return f"{self.width}x{self.height}"


class VideoReader:
    """Read frames from a video file."""

    def __init__(
        self,
        video_path: str | Path,
        sample_fps: float | None = None,
    ) -> None:
        self.video_path = Path(video_path)

        if not self.video_path.exists():
            raise FileNotFoundError(
                f"Video file not found: {self.video_path}"
            )

        self.capture = cv2.VideoCapture(str(self.video_path))

        if not self.capture.isOpened():
            raise RuntimeError(
                f"Unable to open video: {self.video_path}"
            )

        self._metadata = self._read_metadata()

        # Target sampling rate for __iter__ (used by the main
        # pipeline). None/<=0 means "process every frame".
        self.sample_fps = sample_fps

    def _read_metadata(self) -> VideoMetadata:
        """Read video metadata."""

        width = int(
            self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        fps = float(
            self.capture.get(cv2.CAP_PROP_FPS)
        )

        frame_count = int(
            self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0:
            raise RuntimeError(
                "Invalid FPS reported by the video."
            )

        duration = frame_count / fps

        metadata = VideoMetadata(
            path=str(self.video_path),
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_seconds=duration,
        )

        logger.info(
            "Video loaded | resolution=%s | fps=%.2f | "
            "frames=%d | duration=%.2fs",
            metadata.resolution,
            metadata.fps,
            metadata.frame_count,
            metadata.duration_seconds,
        )

        return metadata

    @property
    def metadata(self) -> VideoMetadata:
        """Return video metadata."""
        return self._metadata

    def reset(self) -> None:
        """Reset reader to the first frame."""

        self.capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            0,
        )

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next frame."""

        success, frame = self.capture.read()

        if not success:
            return False, None

        return True, frame

    def iter_frames(
        self,
        sample_every: int = 1,
    ) -> Iterator[
        tuple[int, float, np.ndarray]
    ]:
        """
        Iterate through video frames.

        Parameters
        ----------
        sample_every:
            Process every Nth frame.

        Yields
        ------
        tuple
            frame_number, timestamp_seconds, frame
        """

        if sample_every <= 0:
            raise ValueError(
                "sample_every must be greater than zero."
            )

        self.reset()

        frame_number = 0

        while True:
            success, frame = self.capture.read()

            if not success:
                break

            if frame_number % sample_every == 0:
                timestamp = frame_number / self.metadata.fps

                yield (
                    frame_number,
                    timestamp,
                    frame,
                )

            frame_number += 1

    def _sample_every(self) -> int:
        """Translate self.sample_fps into a frame-skip stride."""

        if not self.sample_fps or self.sample_fps <= 0:
            return 1

        stride = round(self.metadata.fps / self.sample_fps)

        return max(1, stride)

    def __iter__(self) -> Iterator[SampledFrame]:
        """
        Iterate sampled frames as SampledFrame objects.

        Sampling rate is controlled by `sample_fps` passed to the
        constructor (defaults to every frame).
        """

        for frame_number, timestamp, frame in self.iter_frames(
            sample_every=self._sample_every()
        ):
            yield SampledFrame(
                frame_number=frame_number,
                timestamp_seconds=timestamp,
                frame=frame,
            )

    def release(self) -> None:
        """Release the video resource."""

        if self.capture.isOpened():
            self.capture.release()

            logger.info(
                "Video resource released."
            )

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.release()