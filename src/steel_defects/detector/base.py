import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Detection:
    """Detected defect. Coordinates in xyxy in pixels of original image"""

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
    def predict(self, image: NDArray[np.uint8]) -> list[Detection]:
        """Detects defects on an image

        Args:
            image: shape (H, W, 3), dtype=uint8, RGB

        Returns:
            Detections with xyxy coordinates in pixels, sorted by confidence in descending order
            Empty list if defects was not detected

        Raises:
            ValueError if image format is invalid
        """
        ...
