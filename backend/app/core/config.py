"""Application settings, loaded from environment and ``.env``.

All settings are prefixed ``VD_`` so they cannot collide with unrelated variables
on a developer's machine.
"""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Repository root, i.e. the directory containing ``backend/`` and ``frontend/``.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VD_",
        env_file=(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LM Studio -----------------------------------------------------------
    lmstudio_base_url: str = "http://127.0.0.1:1234"
    lmstudio_api_token: str = ""
    lms_cli_path: str = ""
    model_load_timeout_s: float = 300.0
    inference_timeout_s: float = 180.0

    # --- Database ------------------------------------------------------------
    database_url: str = "sqlite+aiosqlite:///./artifacts/visiondiff.db"

    # --- Paths ---------------------------------------------------------------
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    datasets_dir: Path = PROJECT_ROOT / "data" / "datasets"

    # --- Server --------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # --- Hardware ------------------------------------------------------------
    vram_headroom_ratio: float = Field(default=0.10, ge=0.0, le=0.5)
    ffmpeg_path: str = ""

    # --- Reporting -----------------------------------------------------------
    #: Longest edge of a Sample thumbnail embedded in an HTML Report. Big enough
    #: to see what the image was, deliberately too small to re-read the answer
    #: off a rendered invoice — the Report is a record, not a copy of the Dataset.
    report_image_max_edge_px: int = Field(default=320, ge=64, le=1024)

    #: Ceiling on the base64 image payload of one HTML Report. A self-contained
    #: file is only useful if it opens, and 120 Samples at full size would be a
    #: browser-hostile download. Past the budget, thumbnails are dropped and the
    #: Report says how many — the discordant Samples are embedded first, so what
    #: is lost is always the Samples both Models agreed on.
    report_image_budget_mb: float = Field(default=24.0, ge=0.0, le=512.0)

    @field_validator("artifacts_dir", "datasets_dir", mode="after")
    @classmethod
    def _absolutize(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def lmstudio_url(self) -> str:
        """Base URL without a trailing slash, so path joining is unambiguous."""
        return self.lmstudio_base_url.rstrip("/")

    def resolve_lms_cli(self) -> str | None:
        """Locate the ``lms`` CLI, preferring an explicit override.

        LM Studio installs it under the user profile and does not always add it to
        PATH, so the well-known location is checked before giving up.
        """
        if self.lms_cli_path:
            return self.lms_cli_path if Path(self.lms_cli_path).exists() else None
        if found := shutil.which("lms"):
            return found
        default = Path.home() / ".lmstudio" / "bin" / ("lms.exe" if _is_windows() else "lms")
        return str(default) if default.exists() else None

    def resolve_ffmpeg(self) -> str | None:
        if self.ffmpeg_path:
            return self.ffmpeg_path if Path(self.ffmpeg_path).exists() else None
        return shutil.which("ffmpeg")

    def ensure_directories(self) -> None:
        """Create the writable directories the app assumes exist."""
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "cloud").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "reports").mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "cache" / "images").mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)


def _is_windows() -> bool:
    import sys

    return sys.platform == "win32"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton.

    Cached so that ``Depends(get_settings)`` in FastAPI is free, and so tests can
    clear the cache to inject overrides.
    """
    return Settings()
