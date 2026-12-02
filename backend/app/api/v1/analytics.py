from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import (
    CropCycle,
    DroneImage,
    Farm,
    FarmAgronomist,
    Field,
    User,
    UserRole,
)
from app.security import get_current_user


router = APIRouter(prefix="/api/v1/analytics", tags=["Analytics"])


def get_accessible_farm_ids(db: Session, user: User) -> list[str]:
    """Return only farm IDs accessible to the authenticated user."""

    if user.role == UserRole.admin:
        statement = select(Farm.id)

    elif user.role == UserRole.agronomist:
        statement = select(FarmAgronomist.farm_id).where(
            FarmAgronomist.agronomist_id == user.id
        )

    else:
        statement = select(Farm.id).where(Farm.owner_id == user.id)

    return list(db.scalars(statement).all())


@router.get("/overview")
def get_analytics_overview(
    farm_id: str | None = None,
    field_id: str | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    farm_ids = get_accessible_farm_ids(db, user)

    if farm_id is not None:
        if farm_id not in farm_ids:
            raise HTTPException(
                status_code=404,
                detail="Farm not found"
            )
        farm_ids = [farm_id]

    if field_id is not None:
        selected_field = db.scalar(
            select(Field).where(
                Field.id == field_id,
                Field.farm_id.in_(farm_ids)
            )
        )

        if selected_field is None:
            raise HTTPException(
                status_code=404,
                detail="Field not found"
            )

        farm_ids = [selected_field.farm_id]

    if not farm_ids:
        return {
            "total_farms": 0,
            "total_fields": 0,
            "total_area_hectares": 0,
            "total_crop_cycles": 0,
            "active_crop_cycles": 0,
            "total_drone_images": 0,
            "image_storage_bytes": 0,
            "crop_distribution": [],
            "cycle_status_distribution": [],
            "sensor_distribution": [],
            "image_timeline": [],
        }

    if field_id is not None:
        field_ids = [field_id]
    else:
        field_ids = list(
            db.scalars(
                select(Field.id).where(Field.farm_id.in_(farm_ids))
            ).all()
        )

    total_fields = len(field_ids)

    total_area = db.scalar(
        select(func.coalesce(func.sum(Field.area_hectares), 0)).where(
            Field.id.in_(field_ids)
        )
    )

    total_crop_cycles = 0
    active_crop_cycles = 0
    crop_distribution = []
    cycle_status_distribution = []

    if field_ids:
        cycle_query = select(CropCycle).where(
            CropCycle.field_id.in_(field_ids)
        )
        cycles = list(db.scalars(cycle_query).all())

        total_crop_cycles = len(cycles)
        active_crop_cycles = sum(
            1 for cycle in cycles if cycle.status == "active"
        )

        crop_counts = defaultdict(int)
        status_counts = defaultdict(int)

        for cycle in cycles:
            crop_counts[cycle.crop_type] += 1
            status_counts[cycle.status] += 1

        crop_distribution = [
            {"crop_type": crop, "count": count}
            for crop, count in sorted(crop_counts.items())
        ]

        cycle_status_distribution = [
            {"status": status, "count": count}
            for status, count in sorted(status_counts.items())
        ]

    total_drone_images = 0
    image_storage_bytes = 0
    sensor_distribution = []
    image_timeline = []

    if field_ids:
        image_query = select(DroneImage).where(
            DroneImage.field_id.in_(field_ids)
        )
        images = list(db.scalars(image_query).all())

        total_drone_images = len(images)
        image_storage_bytes = sum(
            image.size_bytes for image in images
        )

        sensor_counts = defaultdict(int)
        timeline_counts = defaultdict(int)

        for image in images:
            sensor_counts[image.sensor_type] += 1

            if image.uploaded_at:
                month = image.uploaded_at.strftime("%Y-%m")
                timeline_counts[month] += 1

        sensor_distribution = [
            {"sensor_type": sensor, "count": count}
            for sensor, count in sorted(sensor_counts.items())
        ]

        image_timeline = [
            {"month": month, "count": count}
            for month, count in sorted(timeline_counts.items())
        ]

    return {
        "total_farms": len(farm_ids),
        "total_fields": total_fields,
        "total_area_hectares": round(float(total_area or 0), 2),
        "total_crop_cycles": total_crop_cycles,
        "active_crop_cycles": active_crop_cycles,
        "total_drone_images": total_drone_images,
        "image_storage_bytes": image_storage_bytes,
        "crop_distribution": crop_distribution,
        "cycle_status_distribution": cycle_status_distribution,
        "sensor_distribution": sensor_distribution,
        "image_timeline": image_timeline,
    }
