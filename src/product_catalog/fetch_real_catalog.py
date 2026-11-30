"""Fetch real fashion product images, names, and prices from DummyJSON public API.

Expands the catalog significantly by:
- Fetching ALL available products per category (pagination via skip/limit)
- Including more categories: mens-shirts, tops, womens-tops, womens-dresses,
  mens-shoes, womens-shoes, womens-bags, mens-jackets, sunglasses
- Simulating multi-platform pricing (Amazon.in, Flipkart, Myntra, Ajio) with
  realistic price variance per platform so real price comparisons work
"""

import csv
import random
from pathlib import Path
from urllib.parse import quote_plus

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_IMG_DIR = PROJECT_ROOT / "data" / "raw" / "real_product_images"
CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "product_catalog.csv"

# DummyJSON category → list of Fashion-MNIST compatible categories
CATEGORY_MAP: dict[str, list[str]] = {
    "mens-shirts":   ["Shirt", "T-shirt/top"],
    "tops":          ["T-shirt/top", "Shirt", "Pullover"],
    "womens-tops":   ["T-shirt/top", "Shirt"],
    "womens-dresses": ["Dress"],
    "mens-shoes":    ["Sneaker", "Ankle boot"],
    "womens-shoes":  ["Sandal", "Sneaker", "Ankle boot"],
    "womens-bags":   ["Bag"],
    "sunglasses":    ["T-shirt/top"],   # accessories; mapped loosely
}

# Platform price multipliers (simulate different retail prices)
PLATFORM_MULTIPLIERS = {
    "Amazon.in":  (0.90, 1.05),
    "Flipkart":   (0.92, 1.08),
    "Myntra":     (0.95, 1.12),
    "Ajio":       (0.88, 1.10),
}

random.seed(42)  # reproducible "prices"


def _fetch_all_products(category: str, session: requests.Session) -> list[dict]:
    """Fetch all products for a DummyJSON category using pagination."""
    products = []
    skip = 0
    limit = 30
    while True:
        url = f"https://dummyjson.com/products/category/{category}?limit={limit}&skip={skip}"
        try:
            resp = session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            batch = data.get("products", [])
            if not batch:
                break
            products.extend(batch)
            total = data.get("total", 0)
            skip += limit
            if skip >= total:
                break
        except Exception as e:
            print(f"  Warning: Failed fetching {category} skip={skip}: {e}")
            break
    return products


def _platform_price(base_price: float, platform: str) -> float:
    """Compute a realistic platform-specific price from a base price."""
    lo, hi = PLATFORM_MULTIPLIERS[platform]
    multiplier = random.uniform(lo, hi)
    # Round to nearest ₹/$ sensible value
    return round(base_price * multiplier * 1.0, 2)


def fetch_and_save_real_catalog() -> Path:
    """Download real product images and save product_catalog.csv with multi-platform listings."""
    REAL_IMG_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    unique_product_id = 1
    listing_product_id = 1

    session = requests.Session()
    session.headers.update({"User-Agent": "FashionFindAI/1.0"})

    for dj_cat, fm_cats in CATEGORY_MAP.items():
        print(f"Fetching category: {dj_cat} ...")
        products = _fetch_all_products(dj_cat, session)
        print(f"  → {len(products)} products found")

        for item in products:
            title = item.get("title", f"Fashion Item {unique_product_id}")
            base_price = float(item.get("price", 29.99))
            thumb_url = item.get("thumbnail") or (item.get("images") or [None])[0]
            if not thumb_url:
                continue

            # Download image once, reuse across platforms
            ext = Path(thumb_url.split("?")[0]).suffix or ".jpg"
            img_path = REAL_IMG_DIR / f"real_{unique_product_id:04d}{ext}"
            if not img_path.is_file():
                try:
                    img_resp = session.get(thumb_url, timeout=15)
                    img_resp.raise_for_status()
                    img_path.write_bytes(img_resp.content)
                except Exception as e:
                    print(f"  Warning: Could not download image for {title}: {e}")
                    continue

            encoded_title = quote_plus(title)

            # Create one listing per platform with different prices
            for platform in PLATFORM_MULTIPLIERS:
                platform_price = _platform_price(base_price, platform)
                # Build platform-specific buy link
                if platform == "Amazon.in":
                    link = f"https://www.amazon.in/s?k={encoded_title}&s=price-asc-rank"
                elif platform == "Flipkart":
                    link = f"https://www.flipkart.com/search?q={encoded_title}&sort=price_asc"
                elif platform == "Myntra":
                    slug = title.lower().replace(" ", "-")
                    link = f"https://www.myntra.com/{slug}?sort=Price%20%3A%20Low%20to%20High"
                else:  # Ajio
                    link = f"https://www.ajio.com/search/?text={encoded_title}&sortBy=pricelow"

                rows.append({
                    "product_id": unique_product_id,
                    "product_name": title,
                    "category": fm_cats[0],
                    "all_categories": "|".join(fm_cats),
                    "platform": platform,
                    "price": platform_price,
                    "image_path": img_path.relative_to(PROJECT_ROOT).as_posix(),
                    "image_url": thumb_url,
                    "link": link,
                })
                listing_product_id += 1

            unique_product_id += 1

    with CATALOG_PATH.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "product_id", "product_name", "category", "all_categories",
            "platform", "price", "image_path", "image_url", "link",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    unique_prods = unique_product_id - 1
    print(f"\nSaved {len(rows)} catalog listings ({unique_prods} unique products) to {CATALOG_PATH}")
    return CATALOG_PATH


if __name__ == "__main__":
    fetch_and_save_real_catalog()
