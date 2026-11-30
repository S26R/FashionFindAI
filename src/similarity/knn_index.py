"""KNN-based visual similarity index over the product catalog.

Builds a NearestNeighbors index over unique products (not per-platform listings).
query_by_image() returns the top-N visually similar products with:
  - category-aware filtering: only returns products from the same Fashion-MNIST
    category OR closely related categories, so a Blazer query returns Coats/Shirts,
    not Dresses or Sandals
  - similarity score normalized 0→1 (1 = exact match)
"""

import pickle
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.neighbors import NearestNeighbors

from src.product_catalog.paths import resolve_catalog_image_path
from src.similarity.feature_extractor import extract_visual_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CATALOG_CSV = PROJECT_ROOT / "data" / "raw" / "product_catalog.csv"
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "similarity"
FEATURES_PATH = INDEX_DIR / "product_features.npy"
PRODUCTS_META_PATH = INDEX_DIR / "unique_products.csv"
MODEL_PATH = INDEX_DIR / "knn_similarity.pkl"


# Related category groups: when filtering, also allow these sibling categories
_RELATED_CATEGORIES: dict[str, list[str]] = {
    "Coat":        ["Coat", "Shirt", "T-shirt/top", "Pullover"],
    "Shirt":       ["Shirt", "T-shirt/top", "Pullover", "Coat"],
    "T-shirt/top": ["T-shirt/top", "Shirt", "Pullover"],
    "Pullover":    ["Pullover", "T-shirt/top", "Shirt", "Coat"],
    "Trouser":     ["Trouser", "Dress"],
    "Dress":       ["Dress", "Trouser"],
    "Sandal":      ["Sandal", "Sneaker", "Ankle boot"],
    "Sneaker":     ["Sneaker", "Sandal", "Ankle boot"],
    "Ankle boot":  ["Ankle boot", "Sneaker", "Sandal"],
    "Bag":         ["Bag"],
}


def build_similarity_index(force_rebuild: bool = False) -> tuple[NearestNeighbors, pd.DataFrame, np.ndarray]:
    """Build and persist a KNN NearestNeighbors index for unique catalog products."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if not CATALOG_CSV.is_file():
        raise FileNotFoundError(
            f"Catalog not found at {CATALOG_CSV}. Create or supply data/raw/product_catalog.csv first."
        )

    if (
        not force_rebuild
        and MODEL_PATH.is_file()
        and FEATURES_PATH.is_file()
        and PRODUCTS_META_PATH.is_file()
    ):
        with MODEL_PATH.open("rb") as f:
            knn = pickle.load(f)
        products_df = pd.read_csv(PRODUCTS_META_PATH)
        features = np.load(FEATURES_PATH)
        return knn, products_df, features

    catalog_df = pd.read_csv(CATALOG_CSV)
    # De-duplicate by product_id (keep first entry = first platform)
    products_df = catalog_df.drop_duplicates(subset=["product_id"]).reset_index(drop=True)
    print(f"Building KNN index for {len(products_df)} unique products...")

    feats = []
    valid_indices = []
    for i, row in products_df.iterrows():
        img_path = resolve_catalog_image_path(row["image_path"])
        try:
            vec = extract_visual_features(img_path)
            feats.append(vec)
            valid_indices.append(i)
        except Exception as e:
            print(f"  Warning: Skipping product_id={row['product_id']} ({e})")

    if not feats:
        raise RuntimeError("No valid product images found — cannot build index.")

    products_df = products_df.iloc[valid_indices].reset_index(drop=True)
    features = np.stack(feats)

    n_neighbors = min(20, len(products_df))
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", algorithm="auto")
    knn.fit(features)

    np.save(FEATURES_PATH, features)
    products_df.to_csv(PRODUCTS_META_PATH, index=False)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(knn, f)

    print(f"Built KNN similarity index for {len(products_df)} products.")
    return knn, products_df, features


def query_by_image(
    image_input: Union[str, Path, np.ndarray, Image.Image],
    top_n: int = 6,
    category_filter: Optional[str] = None,
) -> pd.DataFrame:
    """Return top-N visually similar products with distances and similarity scores.

    When category_filter is set, restricts results to related categories only,
    so that an Upper Garment does not get matched to Sandals or Bags.
    """
    knn, products_df, _ = build_similarity_index(force_rebuild=False)
    query_vec = extract_visual_features(image_input).reshape(1, -1)

    # Fetch more candidates than needed so we can filter by category
    n_candidates = min(len(products_df), max(top_n * 4, 20))
    distances, indices = knn.kneighbors(query_vec, n_neighbors=n_candidates)

    results = products_df.iloc[indices[0]].copy()
    results["distance"] = distances[0]
    results["similarity_score"] = (1.0 / (1.0 + results["distance"])).round(4)

    # Category-aware filtering: return only semantically related products
    if category_filter and category_filter != "All":
        allowed_cats = _RELATED_CATEGORIES.get(category_filter, [category_filter])
        if "all_categories" in results.columns:
            # all_categories is a pipe-separated string like "Shirt|T-shirt/top"
            def _any_match(all_cats_str: str) -> bool:
                parts = str(all_cats_str).split("|")
                return any(c in allowed_cats for c in parts)
            filtered = results[results["all_categories"].fillna("").apply(_any_match)]
        else:
            filtered = results[results["category"].isin(allowed_cats)]

        if len(filtered) >= min(top_n, 2):
            results = filtered

    return results.sort_values("distance").head(top_n).reset_index(drop=True)


if __name__ == "__main__":
    build_similarity_index(force_rebuild=True)
