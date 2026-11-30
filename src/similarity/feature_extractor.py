"""Feature extraction utilities for classification and visual similarity search."""

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog


FASHION_MNIST_LABELS = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def _to_pil(image_input: Union[str, Path, np.ndarray, Image.Image]) -> Image.Image:
    """Load or convert an image input to a PIL Image."""
    if isinstance(image_input, Image.Image):
        return image_input
    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return Image.fromarray(image_input.astype(np.uint8))
        return Image.fromarray(cv2.cvtColor(image_input.astype(np.uint8), cv2.COLOR_BGR2RGB))
    return Image.open(image_input)


def _preprocess_for_fashion_mnist(pil_img: Image.Image) -> np.ndarray:
    """Convert a real-world garment crop into a Fashion-MNIST-like 28x28 grayscale array.

    Fashion-MNIST garments are bright objects centered on a black (0) square background.
    """
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    # Square-pad with border median color before resizing
    side = max(h, w)
    border_pixels = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    bg_color = np.median(border_pixels, axis=0).astype(np.uint8)
    square = np.full((side, side, 3), bg_color, dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    square[y_off : y_off + h, x_off : x_off + w] = rgb

    # Isolate center foreground via GrabCut on a compact 64x64 canvas
    small = cv2.resize(square, (64, 64))
    mask = np.zeros((64, 64), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, (6, 6, 52, 52), bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.float32)
    except Exception:
        fg_mask = np.ones((64, 64), dtype=np.float32)

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    if fg_mask.sum() > 20:
        # Ensure foreground is bright on dark background like Fashion-MNIST
        fg_mean = float((gray * fg_mask).sum() / fg_mask.sum())
        if fg_mean < 0.35:
            gray = 1.0 - gray
        gray = gray * fg_mask

    return cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)


def extract_classification_hog(
    image_input: Union[str, Path, np.ndarray, Image.Image],
) -> np.ndarray:
    """Extract 144-dim HOG vector matching Fashion-MNIST KNN training."""
    pil_img = _to_pil(image_input)
    if pil_img.size == (28, 28) and pil_img.mode == "L":
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    else:
        arr = _preprocess_for_fashion_mnist(pil_img)

    vec = hog(
        arr,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    )
    return vec.astype(np.float32)


def extract_visual_features(
    image_input: Union[str, Path, np.ndarray, Image.Image],
) -> np.ndarray:
    """Extract foreground-weighted shape (HOG) + HSV color features for product similarity."""
    pil_rgb = _to_pil(image_input).convert("RGB").resize((64, 64))
    rgb_arr = np.asarray(pil_rgb, dtype=np.uint8)

    # Suppress outer background with GrabCut so outdoor backgrounds do not dominate color
    mask = np.zeros((64, 64), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb_arr, mask, (6, 6, 52, 52), bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if cv2.countNonZero(fg_mask) < 100:
            fg_mask = np.full((64, 64), 255, dtype=np.uint8)
    except Exception:
        fg_mask = np.full((64, 64), 255, dtype=np.uint8)

    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hog_vec = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    )

    # Normalized HSV histogram (H: 8 bins, S: 4 bins, V: 4 bins) over foreground pixels
    hsv_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv_arr], [0, 1, 2], fg_mask, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    # Weight color slightly higher so matching items share both silhouette and color
    combined = np.concatenate([hog_vec * 0.6, hist * 1.4]).astype(np.float32)
    norm = np.linalg.norm(combined)
    return combined / norm if norm > 0 else combined
