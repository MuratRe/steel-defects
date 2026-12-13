import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from steel_defects.detector.base import Detection
from steel_defects.journal.models import InspectionRecord
from steel_defects.journal.repository import add_inspection, get_inspection, list_inspections


def _det(confidence: float, class_id: int = 3) -> Detection:
    x1 = 10 * class_id
    y1 = 10 * class_id + 5
    x2 = x1 + 20
    y2 = y1 + 25
    return Detection(
        class_id=class_id,
        class_name="water_spot",
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [1, 2])
async def test_db_cleaned_between_tests(
    session_factory: async_sessionmaker[AsyncSession], run: int
) -> None:
    async with session_factory() as session, session.begin():
        count = await session.scalar(select(func.count()).select_from(InspectionRecord))
        assert count == 0
        await add_inspection(
            session,
            filename=f"run{run}.jpg",
            width=2048,
            height=1000,
            inference_ms=1.0,
            conf_threshold=0.3,
            model="yolo26s",
            imgsz=640,
            detections=[],
        )


@pytest.mark.asyncio
async def test_add_get_inspection(session_factory: async_sessionmaker[AsyncSession]) -> None:
    det1 = Detection(
        class_id=3, class_name="oil_spot", confidence=0.9, x1=5.0, y1=10.0, x2=50.0, y2=60.0
    )
    det2 = _det(0.1, 5)
    det3 = _det(0.5, 2)
    async with session_factory() as session, session.begin():
        inspection_id = await add_inspection(
            session=session,
            filename="a.jpg",
            width=2048,
            height=1000,
            inference_ms=77,
            conf_threshold=0.3,
            model="yolo26s",
            imgsz=640,
            detections=[det2, det3, det1],
        )

    async with session_factory() as session:
        record = await get_inspection(session, inspection_id)

    assert record is not None
    assert record.filename == "a.jpg"
    assert len(record.detections) == 3
    assert [(d.class_id, d.confidence, d.x1, d.y1, d.x2, d.y2) for d in record.detections] == [
        (3, 0.9, 5.0, 10.0, 50.0, 60.0),
        (2, 0.5, 20.0, 25.0, 40, 50),
        (5, 0.1, 50, 55, 70, 80),
    ]


@pytest.mark.asyncio
async def test_inspection_without_detections(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session, session.begin():
        inspection_id = await add_inspection(
            session,
            filename="clean.jpg",
            width=2048,
            height=1000,
            inference_ms=10.0,
            conf_threshold=0.3,
            model="yolo26s",
            imgsz=640,
            detections=[],
        )

    async with session_factory() as session:
        record = await get_inspection(session, inspection_id)
        rows = await list_inspections(session, limit=10, offset=0)

    assert record is not None
    assert record.detections == []

    [(listed, num_detections)] = rows
    assert listed.id == inspection_id
    assert num_detections == 0


@pytest.mark.asyncio
async def test_add_inspection_not_commit(session_factory: async_sessionmaker[AsyncSession]) -> None:
    async with session_factory() as session:
        inspection_id = await add_inspection(
            session=session,
            filename="a.jpg",
            width=2048,
            height=1000,
            inference_ms=77,
            conf_threshold=0.3,
            model="yolo26s",
            imgsz=640,
            detections=[],
        )

    async with session_factory() as session:
        record = await get_inspection(session=session, inspection_id=inspection_id)

    assert record is None


@pytest.mark.asyncio
async def test_get_non_exist_inspection(session_factory: async_sessionmaker[AsyncSession]) -> None:
    det1 = Detection(
        class_id=3, class_name="oil_spot", confidence=0.9, x1=5.0, y1=10.0, x2=50.0, y2=60.0
    )
    det2 = _det(0.1, 5)
    det3 = _det(0.5, 2)
    async with session_factory() as session, session.begin():
        inspection_id = await add_inspection(
            session=session,
            filename="a.jpg",
            width=2048,
            height=1000,
            inference_ms=77,
            conf_threshold=0.3,
            model="yolo26s",
            imgsz=640,
            detections=[det2, det3, det1],
        )
    async with session_factory() as session:
        record = await get_inspection(session=session, inspection_id=inspection_id + 1)
    assert record is None


@pytest.mark.asyncio
async def test_list_inspection(session_factory: async_sessionmaker[AsyncSession]) -> None:
    det1 = Detection(
        class_id=3, class_name="oil_spot", confidence=0.9, x1=5.0, y1=10.0, x2=50.0, y2=60.0
    )
    det2 = _det(0.1, 5)
    det3 = _det(0.5, 2)
    async with session_factory() as session, session.begin():
        inspection_id1 = await add_inspection(
            session=session,
            filename="a.jpg",
            width=2048,
            height=1000,
            inference_ms=77,
            conf_threshold=0.3,
            model="yolo26s",
            imgsz=640,
            detections=[det2, det3, det1],
        )

    async with session_factory() as session, session.begin():
        inspection_id2 = await add_inspection(
            session=session,
            filename="b.jpg",
            width=2048,
            height=1000,
            inference_ms=66,
            conf_threshold=0.3,
            model="yolo26s",
            imgsz=640,
            detections=[],
        )
    async with session_factory() as session:
        rows = await list_inspections(session=session, limit=5, offset=0)

    assert [(r.id, n) for r, n in rows] == [(inspection_id2, 0), (inspection_id1, 3)]


@pytest.mark.asyncio
async def test_list_limits(session_factory: async_sessionmaker[AsyncSession]) -> None:
    ids = []
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        async with session_factory() as session, session.begin():
            ids.append(
                await add_inspection(
                    session,
                    filename=name,
                    width=2048,
                    height=1000,
                    inference_ms=65,
                    conf_threshold=0.6,
                    model="yolo26s",
                    imgsz=640,
                    detections=[],
                )
            )

    async with session_factory() as session:
        page1 = await list_inspections(session, limit=2, offset=0)
        page2 = await list_inspections(session, limit=2, offset=2)
        page3 = await list_inspections(session, limit=2, offset=4)

    assert [r.id for r, _ in page1] == [ids[2], ids[1]]
    assert [r.id for r, _ in page2] == [ids[0]]
    assert page3 == []
