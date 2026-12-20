"""Runtime configuration.

Every field can be set with an environment variable named ``RESQ_<FIELD>`` (for example
``RESQ_CONF_THRESHOLD=0.3``) or in a ``.env`` file in the working directory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent

TriageName = Literal["CRITICAL", "WARNING", "AMBULATORY"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RESQ_", env_file=".env", extra="ignore", protected_namespaces=()
    )

    # Detection
    model_path: str = str(ROOT_DIR / "yolov8n.pt")
    device: str | None = None  # e.g. "cpu", "0" for the first GPU; None lets Ultralytics pick
    image_size: int = Field(640, gt=0)
    conf_threshold: float = Field(0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(0.45, ge=0.0, le=1.0)
    tiled: bool = False  # sliced inference for small people in aerial/drone images
    tile_size: int = Field(512, ge=64)
    tile_overlap: float = Field(0.2, ge=0.0, lt=0.9)
    tracker: Literal["iou", "bytetrack", "botsort"] = "iou"

    # Body check: a pose model confirms each detection has a human body and reads posture
    # from it. Without it nothing is CRITICAL (posture unknown). See resq_sense/verify.py.
    verify_people: bool = True
    pose_model_path: str = str(ROOT_DIR / "yolov8n-pose.pt")
    verify_min_height: int = Field(48, ge=8)  # px; smaller people are kept but unchecked
    verify_keypoint_conf: float = Field(0.5, ge=0.0, le=1.0)
    # Video: a tracked person is logged only after this many frames in a row at one level
    min_track_frames: int = Field(3, ge=1)

    # Storage
    data_dir: Path = ROOT_DIR / "data"
    snapshots_dir: Path = ROOT_DIR / "snapshots"
    models_dir: Path = ROOT_DIR / "models"
    retention_days: int = Field(30, ge=0)  # 0 keeps incidents forever

    # Privacy of saved crops: blur detected faces, pixelate the whole crop, or keep as is
    privacy: Literal["blur_faces", "pixelate", "off"] = "blur_faces"

    # Alerts
    alert_webhook_url: str | None = None
    alert_min_level: TriageName = "CRITICAL"

    # API
    api_key: str | None = None  # when set, /v1/* needs the X-API-Key header
    max_upload_mb: int = Field(15, gt=0)

    # Logging
    log_level: str = "INFO"
    log_json: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "resq.db"

    def ensure_dirs(self) -> None:
        for directory in (self.data_dir, self.snapshots_dir, self.models_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
