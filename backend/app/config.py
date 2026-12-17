"""Runtime configuration for the WattNEXT FastAPI integration server."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WATTNEXT_", env_file=".env", extra="ignore")

    app_name: str = "WattNEXT Consumer Grievance Intelligence API"
    app_version: str = "0.1.0"
    database_url: str = ""
    sqlite_path: str = str(ROOT_DIR / "wattnext_dev.db")
    cors_origins: str = "http://localhost:5173,http://localhost:3000"
    statement_6_dir: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def uses_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


settings = Settings()
