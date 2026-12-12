import logging
import time
from asyncio import Semaphore
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import (
    text,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from steel_defects.api.factory import build_detector, model_label
from steel_defects.api.schemas import (
    DetectionOut,
    HealthResponse,
    InspectionDetail,
    InspectionSummary,
    PredictResponse,
)
from steel_defects.api.settings import Settings
from steel_defects.detector.base import Detector
from steel_defects.journal.repository import add_inspection, get_inspection, list_inspections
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


async def _get_session(request: Request) -> AsyncGenerator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        yield session


async def _get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


@router.get("/history")
async def history(
    session: Annotated[AsyncSession, Depends(_get_session)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[InspectionSummary]:
    rows = await list_inspections(session=session, limit=limit, offset=offset)
    return [
        InspectionSummary(
            id=r.id,
            inspection_date=r.inspection_date,
            filename=r.filename,
            model=r.model,
            num_detections=n,
        )
        for r, n in rows
    ]


@router.get("/history/{inspection_id}")
async def history_detail(
    session: Annotated[AsyncSession, Depends(_get_session)], inspection_id: int
) -> InspectionDetail:
    inspection = await get_inspection(session=session, inspection_id=inspection_id)
    if inspection is None:
        raise HTTPException(status_code=404, detail="inspection not found")
    return InspectionDetail.model_validate(inspection)


@router.post("/predict")
async def predict(
    file: Annotated[UploadFile, File(description="Image file")],
    detector: Annotated[Detector, Depends(_get_detector)],
    semaphore: Annotated[Semaphore, Depends(_get_semaphore)],
    session: Annotated[AsyncSession, Depends(_get_session)],
    settings: Annotated[Settings, Depends(_get_settings)],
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
    inspection_id = await add_inspection(
        session=session,
        filename=file.filename,
        width=width,
        height=height,
        inference_ms=inference_ms,
        conf_threshold=settings.conf_threshold,
        model=model_label(settings),
        imgsz=settings.imgsz,
        detections=detections,
    )
    await session.commit()
    return PredictResponse(
        width=width,
        height=height,
        inference_ms=inference_ms,
        inspection_id=inspection_id,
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
        engine = create_async_engine(app_settings.database_url())
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

        app.state.session_factory = async_sessionmaker(engine, expire_on_commit=False)
        logger.info("database ready!")
        app.state.detector = detector if detector is not None else build_detector(app_settings)
        app.state.semaphore = Semaphore(1)
        logger.info("detector ready: %s", app_settings.detector)
        yield
        await engine.dispose()
        logger.info("shutting down")

    app = FastAPI(
        title="steel-defects", lifespan=lifespan, max_body_size=app_settings.max_image_bytes
    )
    app.include_router(router)
    return app
