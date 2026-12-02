from io import BytesIO

from PIL import Image, ImageOps


def create_thumbnail(
    image_content: bytes,
    size: tuple[int, int] = (400, 400),
) -> bytes:
    """
    Generate a JPEG thumbnail while preserving the original proportions.
    """
    with Image.open(BytesIO(image_content)) as image:
        image = ImageOps.exif_transpose(image)

        if image.mode != "RGB":
            image = image.convert("RGB")

        image.thumbnail(size, Image.Resampling.LANCZOS)

        output = BytesIO()
        image.save(
            output,
            format="JPEG",
            quality=85,
            optimize=True,
        )

        return output.getvalue()
