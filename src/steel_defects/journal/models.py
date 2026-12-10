from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Integer,
    MetaData,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class InspectionRecord(Base):
    __tablename__ = "inspections"
    __table_args__ = (
        CheckConstraint("width > 0", name="width_positive"),
        CheckConstraint("height > 0", name="height_positive"),
        CheckConstraint("inference_ms >= 0", name="inference_ms_non_negative"),
        CheckConstraint("conf_threshold >= 0 AND conf_threshold <= 1", name="conf_threshold_range"),
        CheckConstraint("trim(model) <> ''", name="model_name_not_empty"),
        CheckConstraint("imgsz > 0", name="imgsz_positive"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    inspection_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    filename: Mapped[str | None] = mapped_column(Text)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    inference_ms: Mapped[float] = mapped_column(Double)
    conf_threshold: Mapped[float] = mapped_column(Double)
    model: Mapped[str] = mapped_column(Text)
    imgsz: Mapped[int] = mapped_column(Integer)

    detections: Mapped[list["DetectionRecord"]] = relationship(
        back_populates="inspection",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by=lambda: DetectionRecord.confidence.desc(),
    )


class DetectionRecord(Base):
    __tablename__ = "detections"
    __table_args__ = (
        CheckConstraint("class_id >= 0", name="class_id_not_negative"),
        CheckConstraint("trim(class_name) <> ''", name="class_name_not_empty"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="confidence_range"),
        CheckConstraint("x1 >= 0 AND y1 >= 0", name="coords_x1y1_non_negative"),
        CheckConstraint("x1 < x2 AND y1 < y2", name="bbox_order"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    inspection_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("inspections.id", ondelete="CASCADE"), index=True
    )
    class_id: Mapped[int] = mapped_column(Integer)
    class_name: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Double)
    x1: Mapped[float] = mapped_column(Double)
    y1: Mapped[float] = mapped_column(Double)
    x2: Mapped[float] = mapped_column(Double)
    y2: Mapped[float] = mapped_column(Double)

    inspection: Mapped[InspectionRecord] = relationship(back_populates="detections")
