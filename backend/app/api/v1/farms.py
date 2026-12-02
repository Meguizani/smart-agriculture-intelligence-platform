from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.db import get_db
from app.models import Farm, FarmAgronomist, Field, User, UserRole
from app.schemas import FarmCreate, FarmOut, FieldCreate, FieldOut, FieldUpdate
from app.security import get_current_user

router = APIRouter(prefix="/api/v1", tags=["Farms and fields"])

def can_access_farm(db: Session, farm: Farm, user: User) -> bool:
    if user.role == UserRole.admin or farm.owner_id == user.id:
        return True
    if user.role == UserRole.agronomist:
        return db.scalar(select(FarmAgronomist.id).where(FarmAgronomist.farm_id == farm.id, FarmAgronomist.agronomist_id == user.id)) is not None
    return False

def get_accessible_farm(db: Session, farm_id: str, user: User) -> Farm:
    farm = db.get(Farm, farm_id)
    if not farm or not can_access_farm(db, farm, user):
        raise HTTPException(status_code=404, detail="Farm not found")
    return farm

@router.post("/farms", response_model=FarmOut, status_code=status.HTTP_201_CREATED)
def create_farm(payload: FarmCreate, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if user.role not in {UserRole.farmer, UserRole.admin}:
        raise HTTPException(status_code=403, detail="Only farmers or administrators can create farms")
    farm = Farm(owner_id=user.id, **payload.model_dump())
    db.add(farm); db.commit(); db.refresh(farm)
    return farm

@router.get("/farms", response_model=list[FarmOut])
def list_farms(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if user.role == UserRole.admin:
        stmt = select(Farm).order_by(Farm.created_at.desc())
    elif user.role == UserRole.agronomist:
        stmt = select(Farm).join(FarmAgronomist).where(FarmAgronomist.agronomist_id == user.id)
    else:
        stmt = select(Farm).where(Farm.owner_id == user.id)
    return list(db.scalars(stmt).all())

@router.get("/farms/{farm_id}", response_model=FarmOut)
def get_farm(farm_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return get_accessible_farm(db, farm_id, user)

@router.post("/farms/{farm_id}/fields", response_model=FieldOut, status_code=status.HTTP_201_CREATED)
def create_field(farm_id: str, payload: FieldCreate, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    farm = get_accessible_farm(db, farm_id, user)
    if user.role == UserRole.agronomist:
        raise HTTPException(status_code=403, detail="Agronomists cannot create fields")
    field = Field(farm_id=farm.id, **payload.model_dump())
    db.add(field); db.commit(); db.refresh(field)
    return field

@router.get("/farms/{farm_id}/fields", response_model=list[FieldOut])
def list_fields(farm_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    farm = get_accessible_farm(db, farm_id, user)
    return list(db.scalars(select(Field).where(Field.farm_id == farm.id).order_by(Field.created_at.desc())).all())

@router.get("/fields/{field_id}", response_model=FieldOut)
def get_field(field_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    field = db.get(Field, field_id)
    if not field:
        raise HTTPException(status_code=404, detail="Field not found")
    get_accessible_farm(db, field.farm_id, user)
    return field
    
    

@router.patch("/fields/{field_id}", response_model=FieldOut)
def update_field(
    field_id: str,
    payload: FieldUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    field = db.get(Field, field_id)

    if not field:
        raise HTTPException(status_code=404, detail="Field not found")

    farm = get_accessible_farm(db, field.farm_id, user)

    if user.role == UserRole.agronomist:
        raise HTTPException(
            status_code=403,
            detail="Agronomists cannot modify fields",
        )

    if user.role != UserRole.admin and farm.owner_id != user.id:
        raise HTTPException(status_code=403, detail="Permission denied")

    updates = payload.model_dump(exclude_unset=True)

    for key, value in updates.items():
        setattr(field, key, value)

    db.commit()
    db.refresh(field)

    return field

@router.delete("/fields/{field_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_field(
    field_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    field = db.get(Field, field_id)

    if not field:
        raise HTTPException(status_code=404, detail="Field not found")

    farm = get_accessible_farm(db, field.farm_id, user)

    if user.role == UserRole.agronomist:
        raise HTTPException(
            status_code=403,
            detail="Agronomists cannot delete fields",
        )

    if user.role != UserRole.admin and farm.owner_id != user.id:
        raise HTTPException(status_code=403, detail="Permission denied")

    if field.crop_cycles or field.images:
        raise HTTPException(
            status_code=409,
            detail="Cannot delete a field with existing crop cycles or images",
        )

    db.delete(field)
    db.commit()

    return None

