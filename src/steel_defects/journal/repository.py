from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from steel_defects.detector.base import Detection
from steel_defects.journal.models import DetectionRecord, InspectionRecord


async def add_inspection(
    session: AsyncSession,
    *,
    filename: str | None,
    width: int,
    height: int,
    inference_ms: float,
    conf_threshold: float,
    model: str,
    imgsz: int,
    detections: Sequence[Detection],
) -> int:
    inspection = InspectionRecord(
        filename=filename,
        width=width,
        height=height,
        inference_ms=inference_ms,
        conf_threshold=conf_threshold,
        model=model,
        imgsz=imgsz,
        detections=[
            DetectionRecord(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                x1=d.x1,
                y1=d.y1,
                x2=d.x2,
                y2=d.y2,
            )
            for d in detections
        ],
    )
    session.add(inspection)
    await session.flush()
    return inspection.id


async def get_inspection(session: AsyncSession, inspection_id: int) -> InspectionRecord | None:
    return await session.get(
        InspectionRecord, inspection_id, options=[selectinload(InspectionRecord.detections)]
    )


async def list_inspections(
    session: AsyncSession, *, limit: int, offset: int
) -> list[tuple[InspectionRecord, int]]:
    stmt = (
        select(InspectionRecord, func.count(DetectionRecord.id))
        .outerjoin(InspectionRecord.detections)
        .group_by(InspectionRecord.id)
        .order_by(InspectionRecord.inspection_date.desc(), InspectionRecord.id.desc())
        .limit(limit)
        .offset(offset)
    )
    result = await session.execute(stmt)
    return list(result.tuples().all())
