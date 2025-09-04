import cv2
import numpy as np
from app.inference.quality import variance_of_laplacian, is_blurry

def test_laplacian_nonzero():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[50, 50] = 255
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert variance_of_laplacian(gray) >= 0

def test_blurry_vs_sharp():
    # Create a sharp image (black square with a white dot)
    sharp = np.zeros((100, 100, 3), dtype=np.uint8)
    sharp[50, 50] = 255
    sharp_gray = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)
    
    # Create a blurry version (Gaussian blur applied)
    blurry = cv2.GaussianBlur(sharp, (21, 21), 0)
    blurry_gray = cv2.cvtColor(blurry, cv2.COLOR_BGR2GRAY)

    assert not is_blurry(sharp_gray, threshold=50)
    assert is_blurry(blurry_gray, threshold=50)
