import math
from dataclasses import dataclass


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
            raise ValueError(f"class_id must be a non-negative, got {self.class_id!r}")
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
