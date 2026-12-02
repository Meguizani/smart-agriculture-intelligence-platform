from datetime import datetime, timezone
from uuid import uuid4
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    Query,
)
from sqlalchemy import select, func
from fastapi.responses import StreamingResponse
from botocore.exceptions import ClientError
from urllib.parse import quote
from sqlalchemy.orm import Session
from app.core.config import settings
from app.db import get_db
from app.models import DroneImage, Field, User, UserRole
from app.security import get_current_user
from app.services.object_storage import get_s3_client, save_thumbnail
from app.services.image_processing import create_thumbnail
from app.api.v1.farms import get_accessible_farm

router = APIRouter(prefix="/api/v1", tags=["Drone images"])

@router.post("/images/upload", status_code=201)
async def upload_image(
    file: UploadFile = File(...),
    sensor_type: str = Form("unknown"),
    field_id: str = Form(...),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    allowed = {"image/jpeg", "image/png", "image/tiff", "image/x-tiff"}

    if file.content_type not in allowed:
        raise HTTPException(415, "Unsupported file type. Use JPEG, PNG or TIFF.")

    if sensor_type not in {"rgb", "multispectral", "unknown"}:
        raise HTTPException(422, "Invalid sensor_type")

    field = db.get(Field, field_id)
    if not field:
        raise HTTPException(404, "Field not found")

    get_accessible_farm(db, field.farm_id, user)

    if user.role == UserRole.agronomist:
        raise HTTPException(403, "Agronomists cannot upload source imagery")

    content = await file.read()

    if not content:
        raise HTTPException(400, "The uploaded file is empty.")

    if len(content) > 250 * 1024 * 1024:
        raise HTTPException(413, "File exceeds the 250 MB starter limit.")

    filename = (file.filename or "image").replace("/", "_").replace("\\", "_")[:200]
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else "bin"

    image_id = str(uuid4())
    object_key = f"fields/{field.id}/original/{image_id}.{suffix}"

    s3 = get_s3_client()

    # 1. Store the original image
    try:
        s3.put_object(
            Bucket=settings.s3_bucket,
            Key=object_key,
            Body=content,
            ContentType=file.content_type,
            Metadata={
                "sensor-type": sensor_type,
                "field-id": field.id,
                "original-filename": filename,
            },
        )
    except Exception as exc:
        raise HTTPException(503, f"Object storage unavailable: {type(exc).__name__}")

    # 2. Save image metadata in PostgreSQL
    image = DroneImage(
        id=image_id,
        field_id=field.id,
        uploaded_by=user.id,
        object_key=object_key,
        original_filename=filename,
        content_type=file.content_type,
        size_bytes=len(content),
        sensor_type=sensor_type,
    )

    try:
        db.add(image)
        db.commit()
    except Exception:
        db.rollback()
        try:
            s3.delete_object(Bucket=settings.s3_bucket, Key=object_key)
        except Exception:
            pass
        raise HTTPException(500, "Image metadata could not be saved")

    # 3. Generate and store the thumbnail separately
    thumbnail_status = "generated"

    try:
        thumbnail_content = create_thumbnail(content)

        thumbnail_key = save_thumbnail(
            field.id,
            image_id,
            thumbnail_content,
        )

    except Exception as exc:
        thumbnail_status = "failed"
        thumbnail_key = None
        print(
            f"Thumbnail generation failed for image {image_id}: "
            f"{type(exc).__name__}: {exc}"
        )

    return {
        "id": image.id,
        "status": "stored",
        "field_id": field.id,
        "sensor_type": sensor_type,
        "object_key": object_key,
        "size_bytes": len(content),
        "thumbnail_status": thumbnail_status,
        "thumbnail_url": (
            f"/api/v1/images/{image.id}/thumbnail"
            if thumbnail_key else None
        ),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }


def stream_s3_object(body):
    """Stream an object from SeaweedFS and close its connection."""
    try:
        yield from body.iter_chunks(chunk_size=1024 * 1024)
    finally:
        body.close()


@router.get("/images/{image_id}")
def get_image(
    image_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    image = db.get(DroneImage, image_id)

    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")

    field = db.get(Field, image.field_id)

    if field is None:
        raise HTTPException(status_code=404, detail="Field not found")

    get_accessible_farm(db, field.farm_id, user)

    try:
        s3_response = get_s3_client().get_object(
            Bucket=settings.s3_bucket,
            Key=image.object_key
        )
        body = s3_response["Body"]

    except ClientError as exc:
        error_code = str(exc.response.get("Error", {}).get("Code", ""))

        if error_code in {"404", "NoSuchKey", "NotFound"}:
            raise HTTPException(
                status_code=404,
                detail="Image file not found in object storage"
            )

        raise HTTPException(
            status_code=503,
            detail="Object storage unavailable"
        )

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Object storage unavailable"
        )

    filename = quote(image.original_filename, safe="")

    headers = {
        "Content-Disposition": f"inline; filename*=UTF-8''{filename}",
        "Content-Length": str(image.size_bytes),
        "X-Content-Type-Options": "nosniff",
    }

    return StreamingResponse(
        stream_s3_object(body),
        media_type=image.content_type,
        headers=headers
    )


@router.get("/images/{image_id}/thumbnail")
def get_image_thumbnail(
    image_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    # 1. Find the image in PostgreSQL
    image = db.get(DroneImage, image_id)

    if image is None:
        raise HTTPException(404, "Image not found")

    # 2. Verify access permissions
    field = db.get(Field, image.field_id)

    if field is None:
        raise HTTPException(404, "Field not found")

    get_accessible_farm(db, field.farm_id, user)

    # 3. Retrieve the thumbnail from SeaweedFS
    thumbnail_key = (
        f"fields/{image.field_id}/thumbnails/{image.id}.jpg"
    )

    try:
        s3_response = get_s3_client().get_object(
            Bucket=settings.s3_bucket,
            Key=thumbnail_key,
        )

        body = s3_response["Body"]

    except ClientError as exc:
        error_code = str(
            exc.response.get("Error", {}).get("Code", "")
        )

        if error_code in {"404", "NoSuchKey", "NotFound"}:
            raise HTTPException(
                404,
                "Thumbnail not found. It may not have been generated.",
            )

        raise HTTPException(503, "Object storage unavailable")

    except Exception:
        raise HTTPException(503, "Object storage unavailable")

    # 4. Return the JPEG thumbnail
    return StreamingResponse(
        stream_s3_object(body),
        media_type="image/jpeg",
        headers={
            "Content-Length": str(s3_response["ContentLength"]),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
        },
    )

@router.get("/images")
def list_images(
    field_id: str,
    sensor_type: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    # 1. Verify that the field exists
    field = db.get(Field, field_id)

    if field is None:
        raise HTTPException(
            status_code=404,
            detail="Field not found"
        )

    # 2. Verify access permissions
    get_accessible_farm(db, field.farm_id, user)

    # 3. Validate sensor filter
    allowed_sensors = {"rgb", "multispectral", "unknown"}

    if sensor_type is not None and sensor_type not in allowed_sensors:
        raise HTTPException(
            status_code=422,
            detail="sensor_type must be rgb, multispectral or unknown"
        )

    # 4. Build database query
    filters = [DroneImage.field_id == field_id]

    if sensor_type is not None:
        filters.append(DroneImage.sensor_type == sensor_type)

    # 5. Count matching images
    total = db.scalar(
        select(func.count())
        .select_from(DroneImage)
        .where(*filters)
    )

    # 6. Retrieve paginated images
    images = db.scalars(
        select(DroneImage)
        .where(*filters)
        .order_by(
            DroneImage.uploaded_at.desc(),
            DroneImage.id.desc()
        )
        .offset(offset)
        .limit(limit)
    ).all()

    # 7. Format response
    items = [
        {
            "id": image.id,
            "field_id": image.field_id,
            "filename": image.original_filename,
            "sensor_type": image.sensor_type,
            "content_type": image.content_type,
            "size_bytes": image.size_bytes,
            "captured_at": (
                image.captured_at.isoformat()
                if image.captured_at else None
            ),
            "uploaded_at": (
                image.uploaded_at.isoformat()
                if image.uploaded_at else None
            ),
            "download_url": f"/api/v1/images/{image.id}",
            "thumbnail_url": f"/api/v1/images/{image.id}/thumbnail"
        }
        for image in images
    ]

    return {
        "field_id": field_id,
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": items
    }
