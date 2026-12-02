# SAIP — Smart Agriculture Intelligence Platform

SAIP is a maize-focused precision agriculture platform designed to support agricultural monitoring and data-driven decision-making, initially targeting Togo.

## Features

- User authentication and role-based access.
- Farm, field and crop cycle management.
- Geospatial data management with PostgreSQL and PostGIS.
- Drone image upload, storage and gallery.
- Preliminary AI-based maize tassel counting using CNN density estimation.
- Persistent ML analysis results and analysis history.

## Machine Learning: Maize Tassel Counting

The current ML module estimates maize tassel counts from agricultural images using a CNN-based density estimation approach.

**Research prototype:** predictions are estimates, not verified ground-truth measurements. Further validation under different field conditions is required.

The trained model checkpoint is not included in this repository.

## Technology Stack

- Frontend: React 19, TypeScript, Vite, Tailwind CSS.
- Backend: Python, FastAPI.
- Database: PostgreSQL, PostGIS.
- Object storage: SeaweedFS (S3-compatible API).
- Cache: Redis.
- Machine learning: PyTorch.
- Infrastructure: Docker and Docker Compose.

## Architecture

The React frontend communicates with the FastAPI backend.
PostgreSQL/PostGIS stores application and geospatial data.
SeaweedFS stores original images.
Redis provides supporting application services.

## Project Structure

- `backend/` — FastAPI application.
- `frontend/` — React web application.
- `checkpoints/` — local ML model checkpoints.
- `data/` — datasets.
- `documentation/` — project documentation.
- `reports/` — research and experiment reports.
- `scripts/ml/` — ML training, evaluation and analysis scripts.
- `docker-compose.yml` — service orchestration.

## Installation

### Requirements

- Docker Engine and Docker Compose.
- Node.js and npm.
- Git.

### 1. Clone the repository

```bash
git clone https://github.com/Meguizani/smart-agriculture-intelligence-platform.git
cd smart-agriculture-intelligence-platform
