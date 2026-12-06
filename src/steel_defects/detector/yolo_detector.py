import logging
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.engine.results import Results

from steel_defects.detector.base import Detection, to_detections, validate_image

logger = logging.getLogger(__name__)


class YoloDetector:
    """Detector backed by Ultralytics YOLO model"""

    def __init__(
        self, weights: Path, device: str = "cpu", threshold: float = 0.3, imgsz: int = 640
    ) -> None:
        """Load the model once; `predict` reuses it.

        Args:
            weights: Path to a YOLO detection checkpoint (.pt).
            device: Inference device, e.g. "cpu" or "cuda:0".
            threshold: Minimum confidence of returned detections, in [0, 1].
            imgsz: Model input size in pixels. Must match the `imgsz` used in training

        Raises:
            FileNotFoundError: If `weights` does not exist.
            ValueError: If `threshold` is outside [0, 1] or the weights are
                not for a detection model.
        """
        if not weights.is_file():
            raise FileNotFoundError(f"weights not found: {weights}")
        if not (0 <= threshold <= 1):
            raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
        self._model = YOLO(weights)
        if self._model.task != "detect":
            raise ValueError(f"expected detection weights, got task={self._model.task!r}")
        self._names: dict[int, str] = dict(self._model.names)
        self._device = device
        self._threshold = threshold
        self._imgsz = imgsz
        logger.info(
            "loaded YOLO weights %s (device=%s, threshold=%.2f, imgsz=%d, classes=%d)",
            weights,
            device,
            threshold,
            imgsz,
            len(self._names),
        )

    def predict(self, image: NDArray[np.uint8]) -> list[Detection]:
        validate_image(image)
        bgr_image = np.ascontiguousarray(image[..., ::-1])
        start = time.perf_counter()
        results = self._model.predict(
            bgr_image, conf=self._threshold, imgsz=self._imgsz, device=self._device, verbose=False
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        result = next(iter(results))
        if not isinstance(result, Results):
            raise TypeError(f"unexpected prediction type: {type(result).__name__}")
        boxes = result.boxes
        if boxes is None:
            raise RuntimeError("model returned no boxes; detection weights expected")
        detections = to_detections(
            boxes.xyxy.tolist(),
            boxes.conf.tolist(),
            boxes.cls.tolist(),
            self._names,
            image.shape[1],
            image.shape[0],
        )
        logger.debug("%d detections in %.1f ms", len(detections), elapsed_ms)
        return detections
