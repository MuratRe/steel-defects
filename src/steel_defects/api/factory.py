from typing import assert_never

from steel_defects.api.settings import Settings
from steel_defects.detector.base import Detector
from steel_defects.detector.fake_detector import FakeDetector
from steel_defects.detector.yolo_detector import YoloDetector


def build_detector(settings: Settings) -> Detector:
    match settings.detector:
        case "yolo":
            return YoloDetector(
                weights=settings.weights,
                device=settings.device,
                threshold=settings.conf_threshold,
                imgsz=settings.imgsz,
            )
        case "fake":
            return FakeDetector()
        case _:
            assert_never(settings.detector)


def model_label(settings: Settings) -> str:
    match settings.detector:
        case "yolo":
            return f"yolo:{settings.weights.stem}"
        case "fake":
            return "fake"
        case _:
            assert_never(settings.detector)
