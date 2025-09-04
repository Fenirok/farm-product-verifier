# app/inference/utils.py
import cv2
import numpy as np
from typing import Tuple, Union


def crop_and_resize(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    expand: float = 0.1,
    size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Crop an image to a bounding box (optionally expanded) and resize.

    Args:
        image: Input image as numpy array (BGR).
        box: (x1, y1, x2, y2) bounding box in pixels.
        expand: Fraction to expand the box by.
        size: Output resize size (width, height).

    Returns:
        Cropped + resized image as numpy array (BGR).
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, box)

    # Clamp to image bounds
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))

    # Expand
    bw, bh = x2 - x1, y2 - y1
    ex, ey = int(bw * expand), int(bh * expand)
    x1e = max(0, x1 - ex)
    y1e = max(0, y1 - ey)
    x2e = min(w, x2 + ex)
    y2e = min(h, y2 + ey)

    crop = image[y1e:y2e, x1e:x2e]

    # If crop invalid, fall back to whole image
    if crop.size == 0:
        crop = image

    return safe_resize(crop, size)


def area_ratio(box: Tuple[int, int, int, int], image_shape: Tuple[int, int]) -> float:
    """
    Compute area ratio of bounding box to whole image.
    """
    h, w = image_shape[:2]
    if w == 0 or h == 0:
        return 0.0
    x1, y1, x2, y2 = map(int, box)
    return max(0.0, ((x2 - x1) * (y2 - y1)) / float(w * h))


def clamp_box(box: Union[Tuple[float, float, float, float], list], image_shape) -> Tuple[int, int, int, int]:
    """
    Clamp a bounding box to image dimensions and return ints.
    """
    h, w = image_shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    return x1, y1, x2, y2


def safe_resize(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """
    Safely resize an image. If image is empty, create black filler.
    """
    if image is None or image.size == 0:
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)
    return cv2.resize(image, size)


def decode_image(file_bytes: bytes) -> np.ndarray:
    """
    Decode raw bytes to an OpenCV BGR numpy array.
    """
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image from bytes")
    return img
