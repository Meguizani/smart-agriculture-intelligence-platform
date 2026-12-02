from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.db import get_db
from app.models import Farm, FarmAgronomist, User, UserRole
from app.schemas import RoleUpdate
from app.security import require_roles

router = APIRouter(prefix="/api/v1/admin", tags=["Administration"])

@router.patch("/users/{user_id}/role")
def update_user_role(user_id: str, payload: RoleUpdate, db: Session = Depends(get_db), admin: User = Depends(require_roles("admin"))):
    try:
        role = UserRole(payload.role)
    except ValueError:
        raise HTTPException(status_code=422, detail="Role must be admin, farmer or agronomist")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    user.role = role; db.commit()
    return {"id": user.id, "email": user.email, "role": user.role.value}

@router.post("/farms/{farm_id}/agronomists/{user_id}")
def assign_agronomist(farm_id: str, user_id: str, db: Session = Depends(get_db), admin: User = Depends(require_roles("admin"))):
    farm = db.get(Farm, farm_id); agronomist = db.get(User, user_id)
    if not farm or not agronomist:
        raise HTTPException(status_code=404, detail="Farm or user not found")
    if agronomist.role != UserRole.agronomist:
        raise HTTPException(status_code=422, detail="User must have agronomist role")
    existing = db.scalar(select(FarmAgronomist).where(FarmAgronomist.farm_id == farm_id, FarmAgronomist.agronomist_id == user_id))
    if existing:
        return {"status": "already_assigned"}
    db.add(FarmAgronomist(farm_id=farm_id, agronomist_id=user_id)); db.commit()
    return {"status": "assigned", "farm_id": farm_id, "agronomist_id": user_id}
