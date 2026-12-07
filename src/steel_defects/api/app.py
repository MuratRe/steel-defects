import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI

from steel_defects.api.factory import build_detector
from steel_defects.api.schemas import HealthResponse
from steel_defects.api.settings import Settings
from steel_defects.detector.base import Detector

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def create_app(settings: Settings | None = None, detector: Detector | None = None) -> FastAPI:
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app_settings = settings if settings is not None else Settings()
        logger.info("settings: %s", app_settings)
        app.state.settings = app_settings
        app.state.detector = detector if detector is not None else build_detector(app_settings)
        app.state.semaphore = asyncio.Semaphore(1)
        logger.info("detector ready: %s", app_settings.detector)
        yield
        logger.info("shutting down")

    app = FastAPI(title="steel-defects", lifespan=lifespan)
    app.include_router(router)
    return app
