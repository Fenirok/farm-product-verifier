# app/inference/effnet_classifier.py
import torch
import timm
import torchvision.transforms as T
from PIL import Image
import re

class EffNetClassifier:
    def __init__(self, model_name: str = "tf_efficientnet_b0", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(model_name, pretrained=True)
        self.model.eval().to(self.device)

        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])

        # Load ImageNet labels
        self.imagenet_labels = self._load_imagenet_labels()

        # Canonical label mapping for your prototype
        self.canonical_map = {
            "apple": [
                "granny smith", "red delicious", "golden delicious",
                "pippin", "apple"
            ],
            "banana": [
                "banana", "plantain"
            ]
        }

    def _load_imagenet_labels(self):
        """Try to load ImageNet class labels bundled with timm or torchvision."""
        try:
            import json, pkgutil
            data = pkgutil.get_data("timm", "data/imagenet_classes.txt")
            if data:
                return [l.decode().strip().lower() for l in data.splitlines()]
        except Exception:
            pass

        # Fallback to torchvision
        try:
            from torchvision.models import resnet50
            from torchvision.models._api import WeightsEnum
            weights = resnet50(weights="IMAGENET1K_V1").weights
            return [w.lower() for w in weights.meta["categories"]]
        except Exception:
            return []

    def _map_to_canonical(self, label: str):
        """Map raw ImageNet label to a canonical class (apple/banana) if possible."""
        label = label.lower()
        for canonical, synonyms in self.canonical_map.items():
            if any(re.search(rf"\b{syn}\b", label) for syn in synonyms):
                return canonical
        return None

    def predict_topk(self, pil_image: Image.Image, k: int = 5):
        """Return top-k ImageNet predictions with raw + canonical labels."""
        x = self.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.nn.functional.softmax(logits, dim=1)[0]

        topk = torch.topk(probs, k)
        results = []
        for idx, prob in zip(topk.indices.cpu().numpy(), topk.values.cpu().numpy()):
            raw_label = self.imagenet_labels[idx] if idx < len(self.imagenet_labels) else str(idx)
            canonical = self._map_to_canonical(raw_label) or "other"
            results.append({
                "label": raw_label,
                "canonical_label": canonical,
                "prob": float(prob)
            })
        return results

    def predict_and_map(self, pil_image: Image.Image):
        """Return the highest-probability canonical label (apple/banana/other)."""
        results = self.predict_topk(pil_image, k=5)
        # Pick highest probability non-"other"
        for r in results:
            if r["canonical_label"] != "other":
                return r
        return results[0] if results else {"label": "unknown", "canonical_label": "other", "prob": 0.0}
