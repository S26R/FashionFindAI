"""KNN clothing classification inference helper.

Region-aware classification with color-guided tiebreaking:
- Each body region has a strict allowed-class list
- When the top KNN vote is ambiguous, the detected garment color shifts the probability
  toward the most likely fashion category for that color in that region.
"""

import pickle
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image

from src.similarity.feature_extractor import FASHION_MNIST_LABELS, extract_classification_hog

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "classification" / "knn_fashion_mnist.pkl"


def load_knn_classifier(model_path: Path = DEFAULT_MODEL_PATH):
    """Load the serialized Fashion-MNIST KNN classifier."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained KNN classifier not found at {model_path}. Run train_knn.py first."
        )
    with model_path.open("rb") as f:
        return pickle.load(f)


# Strict allowed Fashion-MNIST class IDs per body region
# 0=T-shirt/top, 1=Trouser, 2=Pullover, 3=Dress, 4=Coat, 5=Sandal,
# 6=Shirt, 7=Sneaker, 8=Bag, 9=Ankle boot
REGION_ALLOWED_CLASSES: dict[str, list[int]] = {
    "Upper Garment": [0, 2, 4, 6],   # T-shirt/top, Pullover, Coat, Shirt  (no Dress, no Trouser)
    "Lower Garment": [1, 3],          # Trouser, Dress
    "Footwear":      [5, 7, 9],       # Sandal, Sneaker, Ankle boot
    "handbag":       [8],             # Bag
    "backpack":      [8],             # Bag
    "suitcase":      [8],             # Bag
    "tie":           [6],             # Shirt
}

# Color-based prior adjustments: (region, color_name) → {class_id: bonus}
# These nudge the probability of likely categories when color strongly hints at a type
_COLOR_PRIORS: dict[tuple[str, str], dict[int, float]] = {
    # Dark formal colors on Upper Garment lean toward Coat/Shirt over T-shirt
    ("Upper Garment", "Black"):    {4: 0.15, 6: 0.10},   # Coat, Shirt
    ("Upper Garment", "Charcoal"): {4: 0.12, 6: 0.10},
    ("Upper Garment", "Navy"):     {4: 0.12, 6: 0.08},
    ("Upper Garment", "Gray"):     {4: 0.08, 6: 0.06},
    # Bright/vivid colors on Upper Garment lean toward Shirt/T-shirt/top
    ("Upper Garment", "Teal"):     {6: 0.12, 0: 0.08},
    ("Upper Garment", "Blue"):     {6: 0.10, 0: 0.08},
    ("Upper Garment", "Red"):      {0: 0.08, 6: 0.06},
    ("Upper Garment", "Green"):    {0: 0.08, 6: 0.06},
    # Pullover-suggestive: knit textures common in gray/beige/brown on upper
    ("Upper Garment", "Beige"):    {2: 0.08, 6: 0.06},
    ("Upper Garment", "Brown"):    {2: 0.06},
    # Lower garment: dark colors → Trouser; light/bright → could be Dress
    ("Lower Garment", "Black"):    {1: 0.20},   # Trouser
    ("Lower Garment", "Charcoal"): {1: 0.20},
    ("Lower Garment", "Gray"):     {1: 0.18},
    ("Lower Garment", "Navy"):     {1: 0.15},
    ("Lower Garment", "Blue"):     {1: 0.10},
    # Footwear: black shoes → Ankle boot / Sneaker more likely than Sandal
    ("Footwear", "Black"):         {9: 0.15, 7: 0.10},
    ("Footwear", "Charcoal"):      {9: 0.12, 7: 0.08},
    ("Footwear", "White"):         {7: 0.15},   # White sneaker
    ("Footwear", "Brown"):         {9: 0.12},   # Brown boot
    ("Footwear", "Beige"):         {5: 0.10},   # Beige sandal
}


def _apply_color_prior(probs: np.ndarray, region_label: str, color_name: str) -> np.ndarray:
    """Add color-based prior bonuses to the KNN probability vector."""
    key = (region_label, color_name)
    bonuses = _COLOR_PRIORS.get(key, {})
    if not bonuses:
        return probs
    adjusted = probs.copy()
    for cls_id, bonus in bonuses.items():
        adjusted[cls_id] = min(1.0, adjusted[cls_id] + bonus)
    total = adjusted.sum()
    return adjusted / total if total > 0 else adjusted


def classify_garment(
    image_input: Union[str, Path, np.ndarray, Image.Image],
    knn_model: Any | None = None,
    region_label: str | None = None,
    detected_color: str | None = None,
) -> dict[str, Any]:
    """Predict Fashion-MNIST category and class probability for a cropped garment.

    Args:
        image_input: Path, ndarray, or PIL image of the cropped garment.
        knn_model: Pre-loaded KNN model (loaded once and reused for efficiency).
        region_label: Body region hint ('Upper Garment', 'Lower Garment', 'Footwear', etc.).
        detected_color: Dominant color name from color detection (used for tiebreaking).

    Returns:
        dict with 'class_id', 'predicted_category', 'confidence', 'raw_probs'.
    """
    model = knn_model or load_knn_classifier()
    vec = extract_classification_hog(image_input).reshape(1, -1)
    allowed = REGION_ALLOWED_CLASSES.get(region_label or "")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]  # shape (10,)

        # Apply color-based prior nudge before selecting best allowed class
        if region_label and detected_color:
            probs = _apply_color_prior(probs, region_label, detected_color)

        if allowed:
            best_idx = max(allowed, key=lambda idx: float(probs[idx]))
            confidence = round(float(probs[best_idx]), 4)
        else:
            best_idx = int(np.argmax(probs))
            confidence = round(float(probs[best_idx]), 4)
        raw_probs = {FASHION_MNIST_LABELS[i]: round(float(probs[i]), 4) for i in range(len(probs))}
    else:
        best_idx = allowed[0] if allowed and len(allowed) == 1 else int(model.predict(vec)[0])
        confidence = None
        raw_probs = {}

    label = FASHION_MNIST_LABELS[best_idx]
    return {
        "class_id": best_idx,
        "predicted_category": label,
        "confidence": confidence,
        "raw_probs": raw_probs,
    }
