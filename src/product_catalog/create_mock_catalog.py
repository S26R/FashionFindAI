"""Generate a realistic sample product catalog and synthetic garment images."""

import csv
from pathlib import Path

import cv2
import numpy as np


CATEGORIES = [
    ("T-shirt/top", "Classic Cotton T-Shirt"),
    ("Trouser", "Slim Fit Chinos"),
    ("Pullover", "Knit Crewneck Pullover"),
    ("Dress", "A-Line Midi Dress"),
    ("Coat", "Tailored Trench Coat"),
    ("Sandal", "Strappy Summer Sandal"),
    ("Shirt", "Oxford Button-Down Shirt"),
    ("Sneaker", "Low-Top Running Sneaker"),
    ("Bag", "Structured Tote Bag"),
    ("Ankle boot", "Leather Chelsea Boot"),
]

COLORS = [
    ("Navy", (128, 32, 20)),
    ("Crimson", (40, 40, 180)),
    ("Charcoal", (55, 55, 60)),
    ("Olive", (50, 110, 80)),
    ("Cream", (215, 228, 235)),
    ("Denim", (165, 105, 55)),
    ("Light Blue", (230, 195, 120)),
    ("Pink", (165, 115, 225)),
]

PLATFORMS = ["Amazon", "Myntra", "Flipkart", "Ajio"]


def _draw_garment(category: str, bgr_color: tuple[int, int, int], seed: int) -> np.ndarray:
    """Draw a clean synthetic garment silhouette on a light studio background."""
    rng = np.random.default_rng(seed)
    canvas = np.full((224, 224, 3), 242, dtype=np.uint8)

    if category in ("T-shirt/top", "Shirt", "Pullover", "Coat"):
        # Torso + sleeves
        cv2.rectangle(canvas, (70, 55), (154, 175), bgr_color, -1)
        cv2.fillPoly(
            canvas,
            [np.array([[70, 55], [32, 95], [50, 115], [70, 88]])],
            bgr_color,
        )
        cv2.fillPoly(
            canvas,
            [np.array([[154, 55], [192, 95], [174, 115], [154, 88]])],
            bgr_color,
        )
        # Neckline
        cv2.ellipse(canvas, (112, 55), (18, 12), 0, 0, 180, (242, 242, 242), -1)
    elif category == "Trouser":
        cv2.rectangle(canvas, (72, 45), (152, 85), bgr_color, -1)
        cv2.rectangle(canvas, (72, 85), (106, 190), bgr_color, -1)
        cv2.rectangle(canvas, (118, 85), (152, 190), bgr_color, -1)
    elif category == "Dress":
        cv2.rectangle(canvas, (82, 45), (142, 95), bgr_color, -1)
        cv2.fillPoly(
            canvas,
            [np.array([[82, 95], [142, 95], [172, 190], [52, 190]])],
            bgr_color,
        )
    elif category in ("Sneaker", "Sandal", "Ankle boot"):
        top_y = 95 if category == "Ankle boot" else 120
        cv2.rectangle(canvas, (60, top_y), (115, 165), bgr_color, -1)
        cv2.rectangle(canvas, (60, 140), (170, 168), bgr_color, -1)
        cv2.rectangle(canvas, (58, 168), (172, 178), (220, 220, 220), -1)
    elif category == "Bag":
        cv2.rectangle(canvas, (62, 85), (162, 180), bgr_color, -1)
        cv2.ellipse(canvas, (112, 85), (26, 30), 0, 180, 360, bgr_color, 6)

    # Subtle fabric texture noise
    noise = rng.integers(-6, 7, size=canvas.shape, dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return canvas


def build_catalog(output_root: Path | None = None) -> Path:
    """Create sample product images and multi-platform product_catalog.csv."""
    project_root = output_root or Path(__file__).resolve().parents[2]
    img_dir = project_root / "data" / "raw" / "product_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = project_root / "data" / "raw" / "product_catalog.csv"

    rng = np.random.default_rng(42)
    rows = []
    product_id = 1

    for cat_idx, (category, base_name) in enumerate(CATEGORIES):
        for col_idx, (color_name, bgr) in enumerate(COLORS):
            img = _draw_garment(category, bgr, seed=cat_idx * 10 + col_idx)
            img_path = img_dir / f"product_{product_id:03d}.png"
            cv2.imwrite(str(img_path), img)

            base_price = float(rng.uniform(25.0, 140.0))
            for plat_idx, platform in enumerate(PLATFORMS[:3]):
                # Slight realistic price variation across platforms
                platform_price = round(base_price * (0.90 + 0.08 * plat_idx + rng.uniform(-0.03, 0.05)), 2)
                rows.append(
                    {
                        "product_id": product_id,
                        "product_name": f"{color_name} {base_name}",
                        "category": category,
                        "color": color_name,
                        "platform": platform,
                        "price": platform_price,
                        "image_path": img_path.relative_to(project_root).as_posix(),
                        "link": f"https://example-shop.local/{platform.lower()}/item/{product_id}",
                    }
                )
            product_id += 1

    with catalog_path.open("w", newline="", encoding="utf-8") as csvfile:
        fieldnames = [
            "product_id",
            "product_name",
            "category",
            "color",
            "platform",
            "price",
            "image_path",
            "link",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Sample catalog written to {catalog_path} ({len(rows)} listings across {product_id - 1} products)")
    return catalog_path


if __name__ == "__main__":
    build_catalog()
