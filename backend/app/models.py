import enum
import uuid
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Enum, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db import Base

def utcnow():
    return datetime.now(timezone.utc)

class UserRole(str, enum.Enum):
    admin = "admin"
    farmer = "farmer"
    agronomist = "agronomist"

class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(160))
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[UserRole] = mapped_column(Enum(UserRole, name="user_role"), default=UserRole.farmer)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    farms: Mapped[list["Farm"]] = relationship(back_populates="owner")

class Farm(Base):
    __tablename__ = "farms"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(160))
    location: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    owner: Mapped[User] = relationship(back_populates="farms")
    fields: Mapped[list["Field"]] = relationship(back_populates="farm", cascade="all, delete-orphan")
    agronomist_links: Mapped[list["FarmAgronomist"]] = relationship(back_populates="farm", cascade="all, delete-orphan")

class FarmAgronomist(Base):
    __tablename__ = "farm_agronomists"
    __table_args__ = (UniqueConstraint("farm_id", "agronomist_id", name="uq_farm_agronomist"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    farm_id: Mapped[str] = mapped_column(ForeignKey("farms.id", ondelete="CASCADE"), index=True)
    agronomist_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    assigned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    farm: Mapped[Farm] = relationship(back_populates="agronomist_links")

class Field(Base):
    __tablename__ = "fields"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    farm_id: Mapped[str] = mapped_column(ForeignKey("farms.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(160))
    area_hectares: Mapped[float | None] = mapped_column(Float, nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    boundary_geojson: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    farm: Mapped[Farm] = relationship(back_populates="fields")
    crop_cycles: Mapped[list["CropCycle"]] = relationship(back_populates="field", cascade="all, delete-orphan")
    images: Mapped[list["DroneImage"]] = relationship(back_populates="field", cascade="all, delete-orphan")

class CropCycle(Base):
    __tablename__ = "crop_cycles"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    field_id: Mapped[str] = mapped_column(ForeignKey("fields.id", ondelete="CASCADE"), index=True)
    crop_type: Mapped[str] = mapped_column(String(80), default="maize")
    variety: Mapped[str | None] = mapped_column(String(120), nullable=True)
    planting_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expected_harvest_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    season_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="active")
    field: Mapped[Field] = relationship(back_populates="crop_cycles")

class DroneImage(Base):
    __tablename__ = "drone_images"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    field_id: Mapped[str] = mapped_column(ForeignKey("fields.id", ondelete="CASCADE"), index=True)
    uploaded_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    object_key: Mapped[str] = mapped_column(String(512), unique=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(100))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sensor_type: Mapped[str] = mapped_column(String(30))
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    field: Mapped[Field] = relationship(back_populates="images")
    
class MaizeTasselAnalysis(Base):
    __tablename__ = "maize_tassel_analyses"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4())
    )

    image_id: Mapped[str] = mapped_column(
        ForeignKey("drone_images.id", ondelete="CASCADE"),
        index=True
    )

    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id"),
        index=True
    )

    analysis_type: Mapped[str] = mapped_column(
        String(80),
        default="maize_tassel_counting"
    )

    predicted_count: Mapped[float] = mapped_column(Float)

    image_width: Mapped[int] = mapped_column(Integer)
    image_height: Mapped[int] = mapped_column(Integer)

    patch_count: Mapped[int] = mapped_column(Integer)

    model_name: Mapped[str] = mapped_column(String(120))
    checkpoint: Mapped[str] = mapped_column(String(255))

    status: Mapped[str] = mapped_column(
        String(30),
        default="completed"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow
    )
