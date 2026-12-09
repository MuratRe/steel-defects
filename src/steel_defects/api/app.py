import logging
import time
from asyncio import Semaphore
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from steel_defects.api.factory import build_detector
from steel_defects.api.schemas import DetectionOut, HealthResponse, PredictResponse
from steel_defects.api.settings import Settings
from steel_defects.detector.base import Detector
from steel_defects.preprocess import decode_image

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


async def _get_detector(request: Request) -> Detector:
    detector: Detector = request.app.state.detector
    return detector


async def _get_semaphore(request: Request) -> Semaphore:
    semaphore: Semaphore = request.app.state.semaphore
    return semaphore


@router.post("/predict")
async def predict(
    file: Annotated[UploadFile, File(description="Image file")],
    detector: Annotated[Detector, Depends(_get_detector)],
    semaphore: Annotated[Semaphore, Depends(_get_semaphore)],
) -> PredictResponse:
    data = await file.read()
    try:
        image = await run_in_threadpool(decode_image, data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"cannot decode image: {e}") from e

    async with semaphore:
        start = time.perf_counter()
        detections = await run_in_threadpool(detector.predict, image)
        inference_ms = (time.perf_counter() - start) * 1000
    height, width = image.shape[:2]
    return PredictResponse(
        width=width,
        height=height,
        inference_ms=inference_ms,
        detections=[DetectionOut.model_validate(d) for d in detections],
    )


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def create_app(settings: Settings | None = None, detector: Detector | None = None) -> FastAPI:
    configure_logging()
    app_settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        logger.info("settings: %s", app_settings)
        app.state.settings = app_settings
        app.state.detector = detector if detector is not None else build_detector(app_settings)
        app.state.semaphore = Semaphore(1)
        logger.info("detector ready: %s", app_settings.detector)
        yield
        logger.info("shutting down")

    app = FastAPI(
        title="steel-defects", lifespan=lifespan, max_body_size=app_settings.max_image_bytes
    )
    app.include_router(router)
    return app
