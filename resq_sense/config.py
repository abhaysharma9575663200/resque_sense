"""Constants used by the apps. Values come from Settings (environment variables RESQ_*)."""

from .settings import ROOT_DIR, get_settings
from .vision_filters import AVAILABLE_FILTERS, FILTER_NORMAL

_settings = get_settings()
_settings.ensure_dirs()

DEFAULT_MODEL_NAME = _settings.model_path
DEFAULT_CONF_THRESHOLD = _settings.conf_threshold
DEFAULT_IOU_THRESHOLD = _settings.iou_threshold

MODELS_DIR = _settings.models_dir
SNAPSHOTS_DIR = _settings.snapshots_dir
DATA_DIR = _settings.data_dir

COLOR_CRITICAL_HEX = "#ff3b30"
COLOR_WARNING_HEX = "#ff9500"
COLOR_AMBULATORY_HEX = "#34c759"

__all__ = [
    "AVAILABLE_FILTERS",
    "COLOR_AMBULATORY_HEX",
    "COLOR_CRITICAL_HEX",
    "COLOR_WARNING_HEX",
    "DATA_DIR",
    "DEFAULT_CONF_THRESHOLD",
    "DEFAULT_IOU_THRESHOLD",
    "DEFAULT_MODEL_NAME",
    "FILTER_NORMAL",
    "MODELS_DIR",
    "ROOT_DIR",
    "SNAPSHOTS_DIR",
]
