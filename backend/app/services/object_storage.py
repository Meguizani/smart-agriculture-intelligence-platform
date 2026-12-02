
import time

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from app.core.config import settings


def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name="us-east-1",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
        ),
    )


def ensure_bucket() -> None:
    client = get_s3_client()

    for attempt in range(12):
        try:
            client.head_bucket(Bucket=settings.s3_bucket)
            print(f"S3 bucket '{settings.s3_bucket}' is ready.")
            return

        except ClientError as exc:
            error_code = str(
                exc.response.get("Error", {}).get("Code", "")
            )

            if error_code in {"404", "NoSuchBucket", "NotFound"}:
                client.create_bucket(Bucket=settings.s3_bucket)
                print(f"S3 bucket '{settings.s3_bucket}' created.")
                return

            raise

        except Exception:
            if attempt == 11:
                raise

            print(
                f"Waiting for SeaweedFS... "
                f"attempt {attempt + 1}/12"
            )
            time.sleep(5)



def save_thumbnail(
    field_id: str,
    image_id: str,
    thumbnail_content: bytes,
) -> str:
    """Save a JPEG thumbnail separately from the original image."""
    object_key = (
        f"fields/{field_id}/thumbnails/{image_id}.jpg"
    )

    get_s3_client().put_object(
        Bucket=settings.s3_bucket,
        Key=object_key,
        Body=thumbnail_content,
        ContentType="image/jpeg",
        Metadata={
            "field-id": field_id,
            "image-id": image_id,
            "type": "thumbnail",
        },
    )

    return object_key
