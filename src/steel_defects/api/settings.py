from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from steel_defects.paths import ROOT

DetectorKind = Literal["yolo", "fake"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="STEEL_",
        env_file=ROOT / ".env",
        extra="ignore",
    )
    weights: Path = ROOT / "models" / "yolo26s-gc10-l1.pt"
    max_image_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    conf_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    detector: DetectorKind = "yolo"
    imgsz: int = Field(default=640, gt=0)
    device: str = "cpu"
