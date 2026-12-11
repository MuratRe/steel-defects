from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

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
    db_host: str = "127.0.0.1"
    db_port: int = Field(default=5433, gt=0)
    db_user: str = Field(default="steel", validation_alias="POSTGRES_USER")
    db_password: SecretStr = Field(validation_alias="POSTGRES_PASSWORD")
    db_name: str = Field(default="steel", validation_alias="POSTGRES_DB")

    def database_url(self) -> URL:
        return URL.create(
            "postgresql+asyncpg",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )
