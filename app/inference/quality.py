# app/inference/quality.py
import cv2
import numpy as np
from typing import Tuple, Dict, Any

# Default thresholds (tuneable via config if needed)
DEFAULT_BLUR_THRESHOLD: float = 100.0   # lower = blurrier
DEFAULT_MIN_WIDTH: int = 224
DEFAULT_MIN_HEIGHT: int = 224
DEFAULT_BRIGHTNESS_RANGE: Tuple[float, float] = (50.0, 200.0)  # HSV value channel

def variance_of_laplacian(image: np.ndarray) -> float:
    """
    Compute the Laplacian variance of an image.
    Higher values = sharper image.
    """
    return float(cv2.Laplacian(image, cv2.CV_64F).var())

def brightness(image: np.ndarray) -> float:
    """
    Compute average brightness using HSV value channel.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())

def is_blurry(image: np.ndarray, threshold: float = DEFAULT_BLUR_THRESHOLD) -> Tuple[bool, float]:
    """
    Return (is_blurry, variance).
    If variance < threshold → considered blurry.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    v = variance_of_laplacian(gray)
    return v < threshold, v

def resolution_ok(image: np.ndarray, min_w: int = DEFAULT_MIN_WIDTH, min_h: int = DEFAULT_MIN_HEIGHT) -> bool:
    """
    Check if image meets minimum resolution requirements.
    """
    h, w = image.shape[:2]
    return (w >= min_w) and (h >= min_h)

def brightness_ok(image: np.ndarray, min_val: float = DEFAULT_BRIGHTNESS_RANGE[0], max_val: float = DEFAULT_BRIGHTNESS_RANGE[1]) -> Tuple[bool, float]:
    """
    Check if brightness falls within acceptable range.
    Returns (ok, value).
    """
    b = brightness(image)
    return (min_val <= b <= max_val), b

def check_quality(image: np.ndarray) -> Dict[str, Any]:
    """
    Run all quality checks and return a structured result.
    Useful in verifier.py.
    """
    blurry, blur_val = is_blurry(image)
    bright_ok, bright_val = brightness_ok(image)
    res_ok = resolution_ok(image)

    return {
        "blurry": blurry,
        "blur_value": blur_val,
        "brightness_ok": bright_ok,
        "brightness_value": bright_val,
        "resolution_ok": res_ok,
        "accepted": (not blurry) and bright_ok and res_ok
    }
