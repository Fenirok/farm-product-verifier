# farm-product-verifier (skeleton)

This microservice performs product verification for a farmer-to-consumer marketplace using **YOLOv8** (object detection) and **EfficientNet-B0** (fallback classification + quality checks). It is designed for inference only (no training required).

## Quickstart

1. Copy the repository files.
2. Create a `.env` from `.env.example` and tune thresholds.
3. Build and run with Docker:

```bash
docker build -t farm-product-verifier:latest .
docker run -p 8000:8000 farm-product-verifier:latest
```

4. Test endpoint:

```bash
curl -F "product_name=apple" -F "image=@tests/data/apple.jpg" http://localhost:8000/verify
```

## Notes
- Models will download on first inference call (YOLOv8 and timm EfficientNet weights).
- This skeleton uses COCO (YOLO) and ImageNet (EfficientNet) pretrained weights; extend the whitelist if you need additional crops.
- Tune thresholds (blur, min area, class confidence) using small validation images.
