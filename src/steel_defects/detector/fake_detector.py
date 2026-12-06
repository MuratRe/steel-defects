from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from steel_defects.detector.base import Detection, validate_image


class FakeDetector:
    """Test double for `Detector`: returns fixed detections without a model.

    Validates the image like a real detector and records a copy of every
    accepted image in `calls` (invalid images raise and are not recorded).
    """

    def __init__(self, detections: Sequence[Detection] = ()) -> None:
        """
        Args:
            detections: Detections returned by every `predict` call,
                sorted by confidence (descending). Empty by default.
        """
        self._detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
        self.calls: list[NDArray[np.uint8]] = []

    def predict(self, image: NDArray[np.uint8]) -> list[Detection]:
        validate_image(image)
        self.calls.append(image.copy())
        return list(self._detections)
