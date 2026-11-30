"""Product search query generation, HSV color detection, live shopping links, and price comparison."""

from pathlib import Path
from typing import Union
from urllib.parse import quote_plus

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "product_catalog.csv"


# ---------------------------------------------------------------------------
# Color Detection
# ---------------------------------------------------------------------------

def _hsv_to_color_name(h: float, s: float, v: float) -> str:
    """Map OpenCV HSV (H:0-179, S:0-255, V:0-255) to a fashion color name."""
    # Achromatic (low saturation) → black / charcoal / gray / white
    if s < 40:
        if v < 50:
            return "Black"
        if v < 100:
            return "Charcoal"
        if v < 165:
            return "Gray"
        return "White"

    # Chromatic
    if h < 8 or h >= 170:
        return "Pink" if (v > 150 and s < 160) else "Red"
    if h < 18:
        return "Brown" if v < 130 else "Orange"
    if h < 32:
        return "Beige" if s < 90 else "Yellow"
    if h < 80:
        if v < 110 or s < 100:
            return "Olive"
        return "Green"
    if h < 102:
        if v < 130:
            return "Teal"
        return "Cyan"
    if h < 130:
        if v < 90:
            return "Navy"
        if v < 165:
            return "Blue"
        return "Light Blue"
    if h < 155:
        return "Purple"
    return "Pink"


def detect_color_with_confidence(
    image_input: Union[str, Path, np.ndarray, Image.Image],
) -> tuple[str, float]:
    """Detect dominant garment color and pixel-cluster confidence via GrabCut + K-Means.

    Returns:
        (color_name, confidence_0_to_1)
    """
    if isinstance(image_input, (str, Path)):
        img_bgr = cv2.imread(str(image_input))
        if img_bgr is None:
            return "Unknown", 0.0
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        rgb = np.asarray(image_input.convert("RGB"))
    else:
        rgb = cv2.cvtColor(image_input.astype(np.uint8), cv2.COLOR_BGR2RGB)

    # Resize to 96x96 for speed (more pixels than 64x64 → better color sampling)
    small = cv2.resize(rgb, (96, 96))
    mask = np.zeros((96, 96), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, (10, 10, 76, 76), bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
        fg_bool = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except Exception:
        fg_bool = np.ones((96, 96), dtype=bool)

    if fg_bool.sum() < 60:
        fg_bool = np.ones((96, 96), dtype=bool)

    fg_pixels = small[fg_bool]  # shape (N, 3)

    # Convert to HSV in one shot
    hsv_fg = cv2.cvtColor(fg_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)

    # Decide whether to focus on chromatic or all pixels
    sat_mask = hsv_fg[:, 1] > 35
    chroma_ratio = sat_mask.sum() / max(len(hsv_fg), 1)
    if chroma_ratio >= 0.15:
        sample_hsv = hsv_fg[sat_mask]
    else:
        sample_hsv = hsv_fg  # Mostly achromatic (black/white/gray outfit)

    k = min(3, len(sample_hsv))
    if k == 0:
        return "Unknown", 0.0

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(sample_hsv, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)

    counts = np.bincount(labels.flatten(), minlength=k)
    best_cluster = int(np.argmax(counts))
    confidence = round(float(counts[best_cluster] / len(labels)), 4)
    h, s, v = centers[best_cluster]
    color_name = _hsv_to_color_name(float(h), float(s), float(v))
    return color_name, confidence


def detect_dominant_color_name(image_input: Union[str, Path, np.ndarray, Image.Image]) -> str:
    """Return only the dominant color name."""
    color_name, _ = detect_color_with_confidence(image_input)
    return color_name


# ---------------------------------------------------------------------------
# Search Query Generation
# ---------------------------------------------------------------------------

# Maps (region_label, Fashion-MNIST category) → more specific garment term for search
_REGION_CATEGORY_TO_SEARCH_TERM: dict[tuple[str, str], str] = {
    ("Upper Garment", "Coat"):        "Blazer",
    ("Upper Garment", "Pullover"):    "Sweater",
    ("Upper Garment", "T-shirt/top"): "T-Shirt",
    ("Upper Garment", "Shirt"):       "Shirt",
    ("Lower Garment", "Trouser"):     "Trousers",
    ("Lower Garment", "Dress"):       "Skirt",
    ("Footwear", "Sandal"):           "Sandals",
    ("Footwear", "Sneaker"):          "Sneakers",
    ("Footwear", "Ankle boot"):       "Ankle Boots",
    ("handbag", "Bag"):               "Handbag",
    ("backpack", "Bag"):              "Backpack",
}

# Color + region hints for more specific queries
_DARK_FORMAL_COLORS = {"Black", "Charcoal", "Navy"}
_BRIGHT_COLORS = {"Teal", "Red", "Yellow", "Orange", "Green", "Cyan", "Purple", "Pink"}


def generate_search_query(
    image_input: Union[str, Path, np.ndarray, Image.Image],
    predicted_category: str,
    region_label: str | None = None,
) -> str:
    """Build a targeted search query combining color + garment-specific term.

    Examples:
        ("Black", "Coat", "Upper Garment") → "Black Blazer"
        ("Teal", "Shirt", "Upper Garment") → "Teal Shirt"
        ("Gray", "Trouser", "Lower Garment") → "Gray Trousers"
        ("Black", "Sandal", "Footwear") → "Black Ankle Boots"
    """
    color_name, _ = detect_color_with_confidence(image_input)

    # Resolve the display search term using region + category
    region = region_label or ""
    search_term = _REGION_CATEGORY_TO_SEARCH_TERM.get((region, predicted_category))

    if search_term is None:
        # Secondary fallback: region-independent
        clean_cat = predicted_category.replace("/top", "")
        search_term = clean_cat

    # Further refine: dark formal upper garment colors → "Blazer" even if KNN says "Coat"
    if region == "Upper Garment" and color_name in _DARK_FORMAL_COLORS and predicted_category == "Coat":
        search_term = "Blazer"
    # Gray/dark lower garment → "Trousers" over "Dress"
    elif region == "Lower Garment" and color_name in {"Gray", "Charcoal", "Navy", "Black"} and predicted_category == "Dress":
        search_term = "Trousers"

    return f"{color_name} {search_term}".strip()


# ---------------------------------------------------------------------------
# Live Shopping Links
# ---------------------------------------------------------------------------

def get_live_shopping_links(query: str, sort_low_to_high: bool = True) -> list[dict[str, str]]:
    """Build real clickable search URLs across major online shopping platforms."""
    encoded = quote_plus(query)
    slug = query.lower().replace(" ", "-")
    if sort_low_to_high:
        return [
            {"platform": "Amazon.in",       "url": f"https://www.amazon.in/s?k={encoded}&s=price-asc-rank"},
            {"platform": "Flipkart",        "url": f"https://www.flipkart.com/search?q={encoded}&sort=price_asc"},
            {"platform": "Myntra",          "url": f"https://www.myntra.com/{slug}?sort=Price%20%3A%20Low%20to%20High"},
            {"platform": "Ajio",            "url": f"https://www.ajio.com/search/?text={encoded}&sortBy=pricelow"},
            {"platform": "Google Shopping", "url": f"https://www.google.com/search?tbm=shop&q={encoded}&tbs=p_ord:p"},
        ]
    return [
        {"platform": "Amazon.in",       "url": f"https://www.amazon.in/s?k={encoded}"},
        {"platform": "Flipkart",        "url": f"https://www.flipkart.com/search?q={encoded}"},
        {"platform": "Myntra",          "url": f"https://www.myntra.com/{slug}"},
        {"platform": "Ajio",            "url": f"https://www.ajio.com/search/?text={encoded}"},
        {"platform": "Google Shopping", "url": f"https://www.google.com/search?tbm=shop&q={encoded}"},
    ]


# ---------------------------------------------------------------------------
# Price Comparison
# ---------------------------------------------------------------------------

def compare_prices_for_matches(
    similarity_df: pd.DataFrame,
    predicted_category: str,
    catalog_path: Path = CATALOG_PATH,
    sort_by: str = "Price: Lowest to Highest",
    platforms: list[str] | None = None,
) -> pd.DataFrame:
    """Return catalog rows for the KNN-matched products, sorted by price or similarity."""
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Catalog file not found at {catalog_path}")

    catalog_df = pd.read_csv(catalog_path)
    matched_ids = similarity_df["product_id"].tolist()
    listings = catalog_df[catalog_df["product_id"].isin(matched_ids)].copy()

    if platforms:
        listings = listings[listings["platform"].isin(platforms)]

    # Join similarity scores
    if not listings.empty and "distance" in similarity_df.columns:
        sim_lookup = similarity_df.set_index("product_id")[["distance", "similarity_score"]]
        listings = listings.join(sim_lookup, on="product_id")

    listings["predicted_category"] = predicted_category

    if not listings.empty:
        min_price = listings["price"].min()
        listings["is_cheapest"] = listings["price"] == min_price
    else:
        listings["is_cheapest"] = False

    if sort_by == "Price: Highest to Lowest":
        listings = listings.sort_values(["price"], ascending=[False])
    elif sort_by == "Similarity: Highest to Lowest":
        col = "similarity_score" if "similarity_score" in listings.columns else "price"
        listings = listings.sort_values([col], ascending=[False])
    else:
        listings = listings.sort_values(["price"], ascending=[True])

    return listings.reset_index(drop=True)
