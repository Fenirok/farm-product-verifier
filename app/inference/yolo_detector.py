# app/inference/yolo_detector.py

from ultralytics import YOLO
import numpy as np
import cv2
from typing import List, Dict, Union


class YOLODetector:
    """
    Wrapper around Ultralytics YOLOv8 for object detection.

    Supports input as:
      - file path (str)
      - numpy.ndarray (H, W, 3) BGR
      - raw image bytes

    Returns detections in standardized format:
    [
        {"label": str, "conf": float, "box": [x1, y1, x2, y2]}
    ]
    """

    def __init__(self, model_name: str = "yolov8n", conf: float = 0.25, iou: float = 0.45):
        self.model_name = model_name
        self.conf = conf
        self.iou = iou

        # Load model (auto-downloads weights if needed)
        weight_path = model_name + ".pt" if not model_name.endswith(".pt") else model_name
        self.model = YOLO(weight_path)

    def _decode_image(self, img: Union[str, np.ndarray, bytes]) -> Union[str, np.ndarray]:
        """
        Convert input to something YOLO can accept.
        - If str: assume it's a path.
        - If ndarray: ensure it's uint8.
        - If bytes: decode into numpy image.
        """
        if isinstance(img, str):
            return img
        elif isinstance(img, np.ndarray):
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)
            return img
        elif isinstance(img, (bytes, bytearray)):
            arr = np.frombuffer(img, np.uint8)
            decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError("Could not decode image from bytes")
            return decoded
        else:
            raise TypeError(f"Unsupported image type: {type(img)}")

    def predict(self, img: Union[str, np.ndarray, bytes]) -> List[Dict]:
        """
        Run YOLO object detection.
        """
        img_input = self._decode_image(img)

        try:
            results = self.model(img_input, conf=self.conf, iou=self.iou, verbose=False)
        except Exception as e:
            raise RuntimeError(f"YOLO inference failed: {e}")

        detections = []
        for r in results:
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                conf = float(box.conf[0].cpu().numpy())
                clsid = int(box.cls[0].cpu().numpy())
                label = self.model.names.get(clsid, str(clsid)).lower()

                detections.append({
                    "label": label,
                    "conf": conf,
                    "box": xyxy
                })

        return detections
