from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_env: str = "development"
    database_url: str
    s3_endpoint: str = "http://localhost:8333"
    s3_access_key: str
    s3_secret_key: str
    s3_bucket: str = "saip-raw"
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 720
    admin_email: str = "admin@saip.local"
    admin_password: str
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
