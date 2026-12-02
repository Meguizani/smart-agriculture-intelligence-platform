
from datetime import datetime, time, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import CropCycle, Field, User, UserRole
from app.schemas import CropCycleCreate, CropCycleUpdate, CropCycleOut
from app.security import get_current_user
from app.api.v1.farms import get_accessible_farm


router = APIRouter(prefix="/api/v1", tags=["Crop cycles"])


def get_accessible_field(
    db: Session,
    field_id: str,
    user: User,
) -> Field:
    field = db.get(Field, field_id)

    if field is None:
        raise HTTPException(
            status_code=404,
            detail="Field not found",
        )

    get_accessible_farm(db, field.farm_id, user)
    return field


def can_manage_crop_cycles(user: User, field: Field, db: Session) -> bool:
    from app.models import Farm

    farm = db.get(Farm, field.farm_id)

    if farm is None:
        return False

    return (
        user.role == UserRole.admin
        or (
            user.role == UserRole.farmer
            and farm.owner_id == user.id
        )
    )


def date_to_datetime(value):
    """Convert a date to UTC midnight for SQLAlchemy DateTime columns."""
    if value is None:
        return None

    return datetime.combine(
        value,
        time.min,
        tzinfo=timezone.utc,
    )


def validate_existing_dates(
    planting_date,
    expected_harvest_date,
):
    if (
        planting_date is not None
        and expected_harvest_date is not None
        and expected_harvest_date < planting_date
    ):
        raise HTTPException(
            status_code=422,
            detail="Expected harvest date cannot be earlier than planting date.",
        )


@router.post(
    "/fields/{field_id}/crop-cycles",
    response_model=CropCycleOut,
    status_code=status.HTTP_201_CREATED,
)
def create_crop_cycle(
    field_id: str,
    payload: CropCycleCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    field = get_accessible_field(db, field_id, user)

    if not can_manage_crop_cycles(user, field, db):
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to create crop cycles.",
        )

    planting_date = date_to_datetime(payload.planting_date)
    harvest_date = date_to_datetime(payload.expected_harvest_date)

    cycle = CropCycle(
        field_id=field.id,
        crop_type=payload.crop_type,
        variety=payload.variety,
        planting_date=planting_date,
        expected_harvest_date=harvest_date,
        season_label=payload.season_label,
        status=payload.status,
    )

    db.add(cycle)
    db.commit()
    db.refresh(cycle)

    return cycle


@router.get(
    "/fields/{field_id}/crop-cycles",
    response_model=list[CropCycleOut],
)
def list_crop_cycles(
    field_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    field = get_accessible_field(db, field_id, user)

    statement = (
        select(CropCycle)
        .where(CropCycle.field_id == field.id)
        .order_by(CropCycle.planting_date.desc().nullslast())
    )

    return list(db.scalars(statement).all())


@router.get(
    "/crop-cycles/{cycle_id}",
    response_model=CropCycleOut,
)
def get_crop_cycle(
    cycle_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    cycle = db.get(CropCycle, cycle_id)

    if cycle is None:
        raise HTTPException(
            status_code=404,
            detail="Crop cycle not found",
        )

    get_accessible_field(db, cycle.field_id, user)

    return cycle


@router.patch(
    "/crop-cycles/{cycle_id}",
    response_model=CropCycleOut,
)
def update_crop_cycle(
    cycle_id: str,
    payload: CropCycleUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    cycle = db.get(CropCycle, cycle_id)

    if cycle is None:
        raise HTTPException(
            status_code=404,
            detail="Crop cycle not found",
        )

    field = get_accessible_field(db, cycle.field_id, user)

    if not can_manage_crop_cycles(user, field, db):
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to modify crop cycles.",
        )

    updates = payload.model_dump(exclude_unset=True)

    new_planting_date = cycle.planting_date
    new_harvest_date = cycle.expected_harvest_date

    if "planting_date" in updates:
        new_planting_date = date_to_datetime(updates["planting_date"])

    if "expected_harvest_date" in updates:
        new_harvest_date = date_to_datetime(
            updates["expected_harvest_date"]
        )

    validate_existing_dates(
        new_planting_date,
        new_harvest_date,
    )

    for key, value in updates.items():
        if key in {"planting_date", "expected_harvest_date"}:
            value = date_to_datetime(value)

        setattr(cycle, key, value)

    db.commit()
    db.refresh(cycle)

    return cycle


@router.delete(
    "/crop-cycles/{cycle_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_crop_cycle(
    cycle_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    cycle = db.get(CropCycle, cycle_id)

    if cycle is None:
        raise HTTPException(
            status_code=404,
            detail="Crop cycle not found",
        )

    field = get_accessible_field(db, cycle.field_id, user)

    if not can_manage_crop_cycles(user, field, db):
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to delete crop cycles.",
        )

    db.delete(cycle)
    db.commit()

    return None
