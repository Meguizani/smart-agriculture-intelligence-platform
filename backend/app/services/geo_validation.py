from typing import Any

from shapely.geometry import shape
from shapely.validation import explain_validity


def validate_geojson(geojson: dict[str, Any] | None) -> None:
    """
    Validate a GeoJSON field boundary.

    Accepted formats:
    - Polygon
    - MultiPolygon
    - Feature containing a Polygon or MultiPolygon
    - FeatureCollection containing only polygon features

    Raises ValueError when the geometry is invalid.
    """

    if geojson is None:
        return

    if not isinstance(geojson, dict):
        raise ValueError("GeoJSON must be a valid JSON object.")

    geojson_type = geojson.get("type")

    try:
        if geojson_type == "Feature":
            geometry_data = geojson.get("geometry")

            if not isinstance(geometry_data, dict):
                raise ValueError("GeoJSON Feature must contain a geometry.")

            geometries = [shape(geometry_data)]

        elif geojson_type == "FeatureCollection":
            features = geojson.get("features")

            if not isinstance(features, list) or not features:
                raise ValueError("GeoJSON FeatureCollection must contain features.")

            geometries = []

            for feature in features:
                if not isinstance(feature, dict):
                    raise ValueError("Invalid feature in GeoJSON FeatureCollection.")

                geometry_data = feature.get("geometry")

                if not isinstance(geometry_data, dict):
                    raise ValueError("Every feature must contain a geometry.")

                geometries.append(shape(geometry_data))

        elif geojson_type in ("Polygon", "MultiPolygon"):
            geometries = [shape(geojson)]

        else:
            raise ValueError(
                "Only Polygon and MultiPolygon geometries are supported."
            )

        if not geometries:
            raise ValueError("No polygon geometry found.")

        for geometry in geometries:
            if geometry.geom_type not in ("Polygon", "MultiPolygon"):
                raise ValueError(
                    "Field boundaries must contain only Polygon or MultiPolygon geometries."
                )

            if geometry.is_empty:
                raise ValueError("Field boundary cannot be empty.")

            if not geometry.is_valid:
                reason = explain_validity(geometry)
                raise ValueError(f"Invalid field boundary: {reason}")

            if geometry.area <= 0:
                raise ValueError("Field boundary must have a positive area.")

            for longitude, latitude in geometry.exterior.coords if geometry.geom_type == "Polygon" else []:
                if not (-180 <= longitude <= 180):
                    raise ValueError("Longitude must be between -180 and 180.")

                if not (-90 <= latitude <= 90):
                    raise ValueError("Latitude must be between -90 and 90.")

            # Check all polygon rings, including holes and MultiPolygon parts.
            polygons = (
                [geometry]
                if geometry.geom_type == "Polygon"
                else list(geometry.geoms)
            )

            for polygon in polygons:
                for ring in [polygon.exterior, *polygon.interiors]:
                    for longitude, latitude in ring.coords:
                        if not (-180 <= longitude <= 180):
                            raise ValueError(
                                "Longitude must be between -180 and 180."
                            )

                        if not (-90 <= latitude <= 90):
                            raise ValueError(
                                "Latitude must be between -90 and 90."
                            )

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(f"Unable to parse GeoJSON: {str(exc)}") from exc
