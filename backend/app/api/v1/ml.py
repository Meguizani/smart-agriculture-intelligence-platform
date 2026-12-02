
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from botocore.exceptions import ClientError

from app.db import get_db
from app.models import (
    DroneImage,
    Field,
    Farm,
    FarmAgronomist,
    User,
    UserRole,
    MaizeTasselAnalysis,
)
from app.security import get_current_user
from app.api.v1.farms import get_accessible_farm
from app.services.object_storage import get_s3_client
from app.core.config import settings
from app.services.ml.maize_tassel_inference import get_maize_tassel_model


router = APIRouter(
    prefix="/api/v1/ml",
    tags=["Machine Learning"],
)


# ============================================================
# ACCESS CONTROL
# ============================================================

def get_accessible_farm_ids(db: Session, user: User) -> list[str]:
    """Return all farm IDs accessible to the authenticated user."""

    if user.role == UserRole.admin:
        statement = select(Farm.id)

    elif user.role == UserRole.agronomist:
        statement = select(FarmAgronomist.farm_id).where(
            FarmAgronomist.agronomist_id == user.id
        )

    else:
        statement = select(Farm.id).where(
            Farm.owner_id == user.id
        )

    return list(db.scalars(statement).all())


def serialize_analysis(
    analysis: MaizeTasselAnalysis,
    image: DroneImage,
) -> dict:
    """Convert an analysis and its image information into JSON data."""

    return {
        "analysis_id": analysis.id,
        "image_id": analysis.image_id,
        "field_id": image.field_id,
        "filename": image.original_filename,
        "analysis_type": analysis.analysis_type,
        "predicted_count": analysis.predicted_count,
        "image_width": analysis.image_width,
        "image_height": analysis.image_height,
        "patch_count": analysis.patch_count,
        "model": analysis.model_name,
        "checkpoint": analysis.checkpoint,
        "status": analysis.status,
        "analyzed_at": analysis.created_at.isoformat(),
    }


# ============================================================
# MAIZE TASSEL INFERENCE
# ============================================================

@router.post("/images/{image_id}/maize-tassel")
def analyze_maize_tassels(
    image_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    # 1. Retrieve image from database
    image = db.get(DroneImage, image_id)

    if image is None:
        raise HTTPException(
            status_code=404,
            detail="Image not found",
        )

    # 2. Retrieve associated field
    field = db.get(Field, image.field_id)

    if field is None:
        raise HTTPException(
            status_code=404,
            detail="Field not found",
        )

    # 3. Verify user's access to the farm
    get_accessible_farm(db, field.farm_id, user)

    # 4. Retrieve original image from object storage
    try:
        response = get_s3_client().get_object(
            Bucket=settings.s3_bucket,
            Key=image.object_key,
        )

        body = response["Body"]

        try:
            image_bytes = body.read()
        finally:
            body.close()

    except ClientError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve image from object storage",
        ) from exc

    if not image_bytes:
        raise HTTPException(
            status_code=422,
            detail="Stored image is empty",
        )

    # 5. Run maize tassel detection model
    try:
        result = get_maize_tassel_model().predict(image_bytes)

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except (ValueError, OSError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Image analysis failed: {exc}",
        ) from exc

    except Exception as exc:
        print(
            f"MTC inference error: {type(exc).__name__}: {exc}"
        )
        raise HTTPException(
            status_code=500,
            detail="Model inference failed",
        ) from exc

    # 6. Save analysis result in PostgreSQL
    analysis = MaizeTasselAnalysis(
        image_id=image.id,
        user_id=user.id,
        analysis_type="maize_tassel_counting",
        predicted_count=result["predicted_count"],
        image_width=result["image_width"],
        image_height=result["image_height"],
        patch_count=result["patch_count"],
        model_name=result["model"],
        checkpoint=result["checkpoint"],
        status="completed",
    )

    try:
        db.add(analysis)
        db.commit()
        db.refresh(analysis)

    except Exception as exc:
        db.rollback()

        print(
            f"Failed to save maize tassel analysis: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Analysis completed but could not be saved to database",
        ) from exc

    # 7. Return analysis result to frontend
    return {
        "analysis_id": analysis.id,
        "image_id": image.id,
        "field_id": image.field_id,
        "filename": image.original_filename,
        "analysis_type": analysis.analysis_type,
        "predicted_count": result["predicted_count"],
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "patch_count": result["patch_count"],
        "model": result["model"],
        "checkpoint": result["checkpoint"],
        "overlay_base64": result["overlay_base64"],
        "analyzed_at": analysis.created_at.isoformat(),
        "status": analysis.status,
    }


# ============================================================
# GLOBAL ANALYSIS HISTORY
# ============================================================

@router.get("/analyses")
def get_analysis_history(
    farm_id: str | None = None,
    field_id: str | None = None,
    image_id: str | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Return paginated analysis history for accessible farms."""

    farm_ids = get_accessible_farm_ids(db, user)

    if not farm_ids:
        return {
            "total": 0,
            "offset": offset,
            "limit": limit,
            "items": [],
        }

    # Validate requested farm
    if farm_id is not None:
        if farm_id not in farm_ids:
            raise HTTPException(
                status_code=404,
                detail="Farm not found",
            )

        farm_ids = [farm_id]

    # Validate requested field
    if field_id is not None:
        selected_field = db.scalar(
            select(Field).where(
                Field.id == field_id,
                Field.farm_id.in_(farm_ids),
            )
        )

        if selected_field is None:
            raise HTTPException(
                status_code=404,
                detail="Field not found",
            )

    # Build history query
    statement = (
        select(MaizeTasselAnalysis, DroneImage)
        .join(
            DroneImage,
            MaizeTasselAnalysis.image_id == DroneImage.id,
        )
        .join(
            Field,
            DroneImage.field_id == Field.id,
        )
        .where(Field.farm_id.in_(farm_ids))
    )

    count_statement = (
        select(func.count(MaizeTasselAnalysis.id))
        .join(
            DroneImage,
            MaizeTasselAnalysis.image_id == DroneImage.id,
        )
        .join(
            Field,
            DroneImage.field_id == Field.id,
        )
        .where(Field.farm_id.in_(farm_ids))
    )

    if field_id is not None:
        statement = statement.where(
            DroneImage.field_id == field_id
        )
        count_statement = count_statement.where(
            DroneImage.field_id == field_id
        )

    if image_id is not None:
        accessible_image = db.scalar(
            select(DroneImage)
            .join(Field, DroneImage.field_id == Field.id)
            .where(
                DroneImage.id == image_id,
                Field.farm_id.in_(farm_ids),
            )
        )

        if accessible_image is None:
            raise HTTPException(
                status_code=404,
                detail="Image not found",
            )

        statement = statement.where(
            MaizeTasselAnalysis.image_id == image_id
        )
        count_statement = count_statement.where(
            MaizeTasselAnalysis.image_id == image_id
        )

    total = db.scalar(count_statement) or 0

    rows = db.execute(
        statement
        .order_by(MaizeTasselAnalysis.created_at.desc())
        .offset(offset)
        .limit(limit)
    ).all()

    items = [
        serialize_analysis(analysis, image)
        for analysis, image in rows
    ]

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": items,
    }


# ============================================================
# ANALYSIS HISTORY FOR ONE IMAGE
# ============================================================

@router.get("/images/{image_id}/analyses")
def get_image_analysis_history(
    image_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Return the analysis history of one accessible drone image."""

    image = db.get(DroneImage, image_id)

    if image is None:
        raise HTTPException(
            status_code=404,
            detail="Image not found",
        )

    field = db.get(Field, image.field_id)

    if field is None:
        raise HTTPException(
            status_code=404,
            detail="Field not found",
        )

    get_accessible_farm(db, field.farm_id, user)

    count_statement = select(
        func.count(MaizeTasselAnalysis.id)
    ).where(
        MaizeTasselAnalysis.image_id == image_id
    )

    total = db.scalar(count_statement) or 0

    statement = (
        select(MaizeTasselAnalysis)
        .where(MaizeTasselAnalysis.image_id == image_id)
        .order_by(MaizeTasselAnalysis.created_at.desc())
        .offset(offset)
        .limit(limit)
    )

    analyses = list(db.scalars(statement).all())

    return {
        "image_id": image.id,
        "filename": image.original_filename,
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [
            serialize_analysis(analysis, image)
            for analysis in analyses
        ],
    }

