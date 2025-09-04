# app/models.py
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class Detection(BaseModel):
    """
    A single object detection result from YOLO.
    """
    label: str = Field(..., description="Normalized label of the detected object, e.g., 'apple'")
    conf: float = Field(..., ge=0, le=1, description="Confidence score (0–1) of the detection")
    box: List[int] = Field(..., min_items=4, max_items=4,
                           description="Bounding box [x1, y1, x2, y2] in pixel coordinates")
    area_ratio: float = Field(..., ge=0, le=1, description="Ratio of object area to total image area")


class QualityReport(BaseModel):
    """
    Image quality checks: blur, brightness, resolution.
    """
    blur: float = Field(..., description="Blur score (lower = blurrier). Computed via variance of Laplacian")
    brightness: float = Field(..., description="Mean brightness of grayscale image (0–255)")
    resolution: List[int] = Field(..., min_items=2, max_items=2,
                                  description="Image resolution [width, height]")
    result: str = Field(..., description="Overall quality decision: 'ok', 'too_blurry', 'too_dark', etc.")


class VerifyResponse(BaseModel):
    """
    Response returned after verifying an uploaded image against user-provided text.
    """
    accepted: bool = Field(..., description="Whether the image is accepted for the given product")
    reason: str = Field(..., description="Reason for acceptance or rejection")
    yolo: Optional[List[Detection]] = Field(default=None,
                                            description="List of YOLO detections (if any)")
    quality: Optional[QualityReport] = Field(default=None,
                                             description="Image quality report")
    storage_url: Optional[str] = Field(default=None,
                                       description="URL or path where the accepted image is stored")
    debug: Optional[Dict[str, Any]] = Field(default=None,
                                            description="Optional debugging info (e.g., cropped ROI in base64)")
