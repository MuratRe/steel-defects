import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """Detected defect
    Coordinates in xyxy in pixels of original image
    Detection does not know the image size
    """

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError(f"class_id must be non-negative, got {self.class_id!r}")
        if not self.class_name.strip():
            raise ValueError(f"class_name must be a non-blank string, got {self.class_name!r}")
        if not (0 <= self.confidence <= 1):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence!r}")

        coords = (self.x1, self.y1, self.x2, self.y2)
        if not all(math.isfinite(c) for c in coords):
            raise ValueError(f"coordinates must be finite, got {coords}")
        if not (0 <= self.x1 < self.x2):
            raise ValueError(f"need 0 <= x1 < x2, got x1={self.x1}, x2={self.x2}")
        if not (0 <= self.y1 < self.y2):
            raise ValueError(f"need 0 <= y1 < y2, got y1={self.y1}, y2={self.y2}")


def validate_image(image: NDArray[np.uint8]) -> None:
    """Check that image is an (H, W, 3) uint8 array"""
    if image.ndim != 3:
        raise ValueError(f"image must be 3 dimensions (H, W, C), got shape {image.shape}")
    if image.shape[2] != 3:
        raise ValueError(f"image must have 3 channels, got shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"image dtype must be uint8, got {image.dtype}")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"image must be non-empty, got shape {image.shape}")


class Detector(Protocol):
    """Defect detector.

    Implementations are not required to be thread-safe: callers must not
    call `predict` on the same instance concurrently.
    """

    def predict(self, image: NDArray[np.uint8]) -> list[Detection]:
        """Detects defects on an image

        Args:
            image: shape (H, W, 3), dtype=uint8, RGB

        Returns:
            Detections with xyxy coordinates in pixels of the original image, sorted by confidence in descending order
            Empty list if defects were not detected

        Raises:
            ValueError: if image format is invalid
        """
        ...


def to_detections(
    xyxy: Sequence[Sequence[float]],
    confidences: list[float],
    class_ids: list[float],
    names: dict[int, str],
    width: int,
    height: int,
) -> list[Detection]:
    """Convert raw model outputs to detections clipped to the image.

    Boxes that are empty after clipping are dropped.

    Returns:
        Detections sorted by confidence in descending order.

    Raises:
        ValueError: If input lengths differ or a class id is not in `names`.
    """
    detections: list[Detection] = []
    dropped = 0
    for (x1, y1, x2, y2), conf, cls in zip(xyxy, confidences, class_ids, strict=True):
        if int(cls) not in names:
            raise ValueError(f"unknown class id {int(cls)}, known ids: {sorted(names)}")
        x1 = max(0.0, x1)
        y1 = max(0.0, y1)
        x2 = min(float(width), x2)
        y2 = min(float(height), y2)
        if x2 <= x1 or y2 <= y1:
            dropped += 1
            continue
        detections.append(
            Detection(
                class_id=int(cls),
                class_name=names[int(cls)],
                confidence=float(conf),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    if dropped:
        logger.warning("%d degenerate boxes after clipping were dropped", dropped)
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections
