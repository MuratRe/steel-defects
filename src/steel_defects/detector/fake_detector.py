from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from steel_defects.detector.base import Detection, validate_image


class FakeDetector:
    def __init__(self, detections: Sequence[Detection] = ()) -> None:
        self._detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
        self.calls: list[NDArray[np.uint8]] = []

    def predict(self, image: NDArray[np.uint8]) -> list[Detection]:
        self.calls.append(image.copy())
        validate_image(image)
        return list(self._detections)
