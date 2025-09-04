import os
import pytest
from app.services.verifier import VerifierService
from app.config import get_settings

settings = get_settings()
verifier = VerifierService()

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

@pytest.mark.parametrize("image_file,text,expected", [
    ("apple_good.jpg", "apple", True),
    ("apple_blurry.jpg", "apple", False),
    ("apple_and_banana.jpg", "apple", False),
    ("banana_good.jpg", "banana", True),
])
def test_verifier_pipeline(image_file, text, expected):
    image_path = os.path.join(DATA_DIR, image_file)
    if not os.path.exists(image_path):
        pytest.skip(f"Test image {image_file} not found.")
    
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    
    result = verifier.verify(image_bytes, expected_label=text)
    assert result["accepted"] == expected
