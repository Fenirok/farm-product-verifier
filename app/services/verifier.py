# app/services/verifier.py
import io
import base64
import cv2
import numpy as np
from PIL import Image
from app.inference.yolo_detector import YOLODetector
from app.inference.effnet_classifier import EffNetClassifier
from app.inference import quality as qmod
from app.inference.utils import crop_and_resize, area_ratio
from app.services.storage import LocalStorage
from app.config import get_settings
import json


class VerifierService:
    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.yolo = YOLODetector(
            model_name=self.settings.YOLO_MODEL,
            conf=self.settings.YOLO_CONF,
            iou=self.settings.YOLO_IOU,
        )
        self.eff = EffNetClassifier(model_name=self.settings.EFFNET_MODEL)
        self.storage = LocalStorage(self.settings.STORAGE_PATH)

        # load whitelist with canonical mapping
        with open("app/data/whitelist.json", "r") as f:
            self.whitelist = json.load(f)

        # build synonym -> canonical map
        self.syn2canon = {}
        for canon, synonyms in self.whitelist.items():
            for s in synonyms:
                self.syn2canon[s.lower()] = canon.lower()

    def _normalize(self, name: str) -> str | None:
        """Return canonical name if in whitelist, else None."""
        return self.syn2canon.get(name.strip().lower())

    def _quality_check(self, img, w, h):
        """Run blur, brightness, resolution checks."""
        is_blur, blur_val = qmod.is_blurry(img, self.settings.BLUR_THRESHOLD)
        bright = qmod.brightness(img)
        res_ok = qmod.resolution_ok(img, self.settings.MIN_WIDTH, self.settings.MIN_HEIGHT)
        return {
            "is_blur": is_blur,
            "blur": blur_val,
            "brightness": bright,
            "resolution": [w, h],
            "res_ok": res_ok,
        }

    def verify_bytes(self, product_name: str, image_bytes: bytes, uploader_id: str = None):
        product = self._normalize(product_name)
        if not product:
            return {"accepted": False, "reason": "invalid_category"}

        # decode image
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"accepted": False, "reason": "invalid_image"}

        h, w = img.shape[:2]

        # run yolo
        detections = self.yolo.predict(img)
        dets = []
        for d in detections:
            box = d["box"]
            ar = area_ratio(box, img.shape)
            dets.append(
                {
                    "label": d["label"],
                    "conf": d["conf"],
                    "box": box,
                    "area_ratio": ar,
                }
            )

        # filter tiny boxes
        dets_filtered = [
            d
            for d in dets
            if d["area_ratio"] >= self.settings.MIN_AREA_RATIO
            and ((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
            >= self.settings.MIN_BOX_PIXELS
        ]

        # ----------------------------
        # Case 1: no detections → fallback to EffNet
        # ----------------------------
        if not dets_filtered:
            pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            topk = self.eff.predict_topk(pil, k=5)

            matched = False
            for t in topk:
                norm = self._normalize(t["label"])
                if norm == product and t["prob"] >= self.settings.CLASS_CONFIDENCE_THRESHOLD:
                    matched = True
                    break

            if not matched:
                return {
                    "accepted": False,
                    "reason": "class_mismatch",
                    "yolo": dets,
                    "classifier_topk": topk,
                }

            # quality check whole image
            quality = self._quality_check(img, w, h)
            if quality["is_blur"] or not quality["res_ok"]:
                return {
                    "accepted": False,
                    "reason": "low_quality",
                    "quality": quality,
                }

            path = self.storage.save_bytes(image_bytes)
            return {
                "accepted": True,
                "reason": "accepted",
                "yolo": dets,
                "quality": quality,
                "storage_url": path,
            }

        # ----------------------------
        # Case 2: detections present
        # ----------------------------
        # normalize detected labels
        labels = {self._normalize(l["label"]) for l in dets_filtered}
        # remove None (not in whitelist)
        labels = {l for l in labels if l is not None}

        # reject if no valid labels at all
        if not labels:
            return {"accepted": False, "reason": "no_valid_object_detected", "yolo": dets_filtered}

        # reject if any label doesn't match the product
        if any(l != product for l in labels):
            return {"accepted": False, "reason": "mixed_objects", "yolo": dets_filtered}

        # choose largest detection
        best = max(dets_filtered, key=lambda x: x["area_ratio"])
        crop = crop_and_resize(img, best["box"], expand=0.1, size=(224, 224))

        quality = self._quality_check(crop, w, h)
        if quality["is_blur"] or not quality["res_ok"]:
            return {
                "accepted": False,
                "reason": "low_quality",
                "yolo": dets_filtered,
                "quality": quality,
            }

        path = self.storage.save_bytes(image_bytes)

        # add debug crop
        _, crop_jpg = cv2.imencode(".jpg", crop)
        crop_b64 = base64.b64encode(crop_jpg.tobytes()).decode("utf-8")

        return {
            "accepted": True,
            "reason": "accepted",
            "yolo": dets_filtered,
            "quality": quality,
            "storage_url": path,
            "debug": {"best_crop": crop_b64},
        }
