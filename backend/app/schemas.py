from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
)

from app.services.geo_validation import validate_geojson
from datetime import date
from typing import Literal

from pydantic import model_validator

class UserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=160)
    password: str = Field(min_length=10, max_length=128)

class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime

class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"

class FarmCreate(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    location: str = Field(min_length=2, max_length=255)
    description: str | None = None

class FarmOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    owner_id: str
    name: str
    location: str
    description: str | None
    created_at: datetime

class FieldCreate(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    area_hectares: float | None = Field(default=None, gt=0)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    boundary_geojson: dict | None = None
    notes: str | None = None

    @field_validator("boundary_geojson")
    @classmethod
    def validate_boundary(cls, value):
        validate_geojson(value)
        return value


class FieldUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=160)
    area_hectares: float | None = Field(default=None, gt=0)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    boundary_geojson: dict | None = None
    notes: str | None = None

    @field_validator("boundary_geojson")
    @classmethod
    def validate_boundary(cls, value):
        validate_geojson(value)
        return value
class FieldOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    farm_id: str
    name: str
    area_hectares: float | None
    latitude: float | None
    longitude: float | None
    boundary_geojson: dict | None
    notes: str | None
    created_at: datetime

class RoleUpdate(BaseModel):
    role: str
class CropCycleCreate(BaseModel):
    crop_type: str = Field(default="maize", min_length=2, max_length=80)
    variety: str | None = Field(default=None, max_length=120)
    planting_date: date | None = None
    expected_harvest_date: date | None = None
    season_label: str | None = Field(default=None, max_length=80)
    status: Literal["planned", "active", "completed", "cancelled"] = "planned"

    @model_validator(mode="after")
    def validate_dates(self):
        if (
            self.planting_date is not None
            and self.expected_harvest_date is not None
            and self.expected_harvest_date < self.planting_date
        ):
            raise ValueError(
                "Expected harvest date cannot be earlier than planting date."
            )
        return self


class CropCycleUpdate(BaseModel):
    crop_type: str | None = Field(default=None, min_length=2, max_length=80)
    variety: str | None = Field(default=None, max_length=120)
    planting_date: date | None = None
    expected_harvest_date: date | None = None
    season_label: str | None = Field(default=None, max_length=80)
    status: Literal["planned", "active", "completed", "cancelled"] | None = None

    @model_validator(mode="after")
    def validate_dates(self):
        if (
            self.planting_date is not None
            and self.expected_harvest_date is not None
            and self.expected_harvest_date < self.planting_date
        ):
            raise ValueError(
                "Expected harvest date cannot be earlier than planting date."
            )
        return self


class CropCycleOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    field_id: str
    crop_type: str
    variety: str | None
    planting_date: datetime | None
    expected_harvest_date: datetime | None
    season_label: str | None
    status: str
