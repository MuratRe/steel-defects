from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    status: Literal["ok"]


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class PredictResponse(BaseModel):
    width: int
    height: int
    inference_ms: float
    detections: list[DetectionOut]
