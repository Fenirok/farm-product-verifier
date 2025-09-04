# app/config.py
import os
from functools import lru_cache
from pathlib import Path

class Settings:
    """
    Centralized configuration for the farm-product-verifier microservice.
    Values are loaded from environment variables with sane defaults.
    """

    # ========== General ==========
    DEBUG: bool = bool(int(os.getenv("DEBUG", "0")))
    PRELOAD_MODELS: bool = bool(int(os.getenv("PRELOAD_MODELS", "1")))  # preload YOLO/EffNet at startup

    # ========== Server ==========
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    ALLOWED_ORIGINS: list[str] = os.getenv("ALLOWED_ORIGINS", "*").split(",")

    # ========== YOLO ==========
    YOLO_MODEL: str = os.getenv("YOLO_MODEL", "yolov8n")  # lightweight by default
    YOLO_CONF: float = float(os.getenv("YOLO_CONF", 0.25))
    YOLO_IOU: float = float(os.getenv("YOLO_IOU", 0.45))

    # ========== EfficientNet ==========
    EFFNET_MODEL: str = os.getenv("EFFNET_MODEL", "tf_efficientnet_b0")
    CLASS_CONFIDENCE_THRESHOLD: float = float(os.getenv("CLASS_CONFIDENCE_THRESHOLD", 0.5))

    # ========== Image Quality ==========
    BLUR_THRESHOLD: float = float(os.getenv("BLUR_THRESHOLD", 100.0))  # Laplacian variance threshold
    MIN_WIDTH: int = int(os.getenv("MIN_WIDTH", 128))
    MIN_HEIGHT: int = int(os.getenv("MIN_HEIGHT", 128))
    MIN_AREA_RATIO: float = float(os.getenv("MIN_AREA_RATIO", 0.01))  # object must occupy X% of image
    MIN_BOX_PIXELS: int = int(os.getenv("MIN_BOX_PIXELS", 1500))  # minimum bounding box size in pixels

    # ========== Storage ==========
    STORAGE_BACKEND: str = os.getenv("STORAGE_BACKEND", "local")  # "local" | "s3"
    STORAGE_PATH: str = str(Path(os.getenv("STORAGE_PATH", "./uploads")).expanduser().resolve())

    # ========== Security ==========
    MAX_UPLOAD_SIZE: int = int(os.getenv("MAX_UPLOAD_SIZE", 5 * 1024 * 1024))  # 5 MB
    ALLOWED_EXTENSIONS: set[str] = {ext.lower() for ext in os.getenv(
        "ALLOWED_EXTENSIONS", "png,jpg,jpeg"
    ).split(",")}

    # ========== Data ==========
    WHITELIST_PATH: str = str(
        Path(os.getenv("WHITELIST_PATH", "./app/data/whitelist.json")).expanduser().resolve()
    )


@lru_cache()
def get_settings() -> Settings:
    """
    Singleton accessor for settings.
    Ensures only one instance of Settings is created and reused.
    """
    return Settings()
