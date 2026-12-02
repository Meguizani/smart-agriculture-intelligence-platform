# Architecture decisions — SAIP v1

- Initial crop: maize; initial deployment context: Togo.
- Accept RGB and multispectral sources without assuming a specific drone or sensor.
- Preserve original uploads in object storage; never overwrite raw files.
- PostgreSQL/PostGIS stores structured and geospatial metadata.
- MinIO stores images, orthomosaics, rasters and generated artifacts.
- FastAPI exposes the application API.
- Redis is reserved for background job coordination; a task worker will be added next.
- Start with Docker Compose. Introduce Kafka/Kubernetes only when justified by measured scale.
- GPU acceleration is optional; maintain CPU-compatible development and testing.
- Agronomic recommendations require soil/crop/weather context and local expert validation.
