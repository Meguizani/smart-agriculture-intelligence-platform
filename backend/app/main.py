from contextlib import asynccontextmanager
from app.api.v1.crop_cycles import router as crop_cycles_router
from app.api.v1.analytics import router as analytics_router
from app.api.v1.ml import router as ml_router
from fastapi import FastAPI
from app.api.v1.auth import router as auth_router
from app.api.v1.farms import router as farms_router
from app.api.v1.admin import router as admin_router
from app.api.v1.routes import router as images_router
from app.core.config import settings
from app.db import Base, SessionLocal, engine
from app.models import User, UserRole
from app.security import hash_password
from app.services.object_storage import ensure_bucket

def initialize_database():
    # Local-development bootstrap; use Alembic migrations before production.
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        admin = db.query(User).filter(User.email == settings.admin_email.lower()).first()
        if not admin:
            db.add(User(email=settings.admin_email.lower(), full_name="SAIP Administrator", password_hash=hash_password(settings.admin_password), role=UserRole.admin))
            db.commit()

@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    ensure_bucket()
    yield

app = FastAPI(title="SAIP API", version="0.2.0", description="Smart Agriculture Intelligence Platform — multi-user agricultural management API", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "service": "saip-api", "version": "0.2.0"}

app.include_router(auth_router)
app.include_router(farms_router)
app.include_router(admin_router)
app.include_router(images_router)
app.include_router(crop_cycles_router)

app.include_router(analytics_router)

app.include_router(ml_router)
