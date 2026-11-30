"""End-to-end verification test for the FashionFind AI pipeline."""

from pathlib import Path

import cv2
import numpy as np

from src.app.views import analysis, home, model_performance, price_compare
from src.classification.predict import classify_garment, load_knn_classifier
from src.detection.clothing_detector import detect_and_crop
from src.product_search.catalog_query import compare_prices_for_matches, generate_search_query
from src.similarity.knn_index import query_by_image


def _create_sample_outfit_image(output_path: Path) -> Path:
    """Create a deterministic full-body outfit image for local pipeline verification."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((600, 360, 3), 235, dtype=np.uint8)

    cv2.circle(image, (180, 90), 45, (70, 140, 210), -1)
    cv2.rectangle(image, (120, 145), (240, 330), (35, 70, 170), -1)
    cv2.rectangle(image, (125, 330), (235, 500), (120, 120, 120), -1)
    cv2.rectangle(image, (125, 500), (175, 570), (20, 20, 20), -1)
    cv2.rectangle(image, (185, 500), (235, 570), (20, 20, 20), -1)
    cv2.imwrite(str(output_path), image)
    return output_path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    tmp_dir = project_root / "data" / "processed" / "verify_test"
    sample_img = _create_sample_outfit_image(tmp_dir / "sample_outfit.png")

    pose_weights = project_root / "data" / "raw" / "yolov5" / "yolov8n-pose.pt"
    yolo_weights = project_root / "data" / "raw" / "yolov5" / "yolov5su.pt"
    if not yolo_weights.is_file():
        yolo_weights = project_root / "data" / "raw" / "yolov5" / "yolov5s.pt"

    crops, annotated_path = detect_and_crop(
        sample_img,
        tmp_dir / "crops",
        yolo_weights=yolo_weights if yolo_weights.is_file() else None,
        pose_weights=pose_weights if pose_weights.is_file() else None,
    )
    assert len(crops) >= 1, "Expected at least 1 detected clothing region"
    assert annotated_path.is_file(), "Expected annotated outfit image to be saved"

    knn_model = load_knn_classifier()
    for item in crops:
        cls_res = classify_garment(
            item["crop_path"],
            knn_model=knn_model,
            region_label=item["region_label"],
        )
        query = generate_search_query(item["crop_path"], cls_res["predicted_category"])
        sim_df = query_by_image(item["crop_path"], top_n=5)
        assert len(sim_df) == 5, "Expected top-5 similarity results"

        prices_df = compare_prices_for_matches(sim_df, cls_res["predicted_category"])
        assert not prices_df.empty, "Expected multi-platform price comparison rows"
        assert prices_df["is_cheapest"].any(), "Expected cheapest option to be flagged"

        print(
            f"Item #{item['item_id']} ({item['region_label']}): "
            f"KNN={cls_res['predicted_category']} | Query='{query}' | "
            f"Top match={sim_df.iloc[0]['product_name']} (sim={sim_df.iloc[0]['similarity_score']}) | "
            f"Cheapest demo price=₹{prices_df.iloc[0]['price']:.2f} "
            f"from {prices_df.iloc[0]['platform']}"
        )

    # Confirm all view callables are importable
    for mod in (home, analysis, price_compare, model_performance):
        assert callable(mod.render)

    print("ALL END-TO-END CHECKS PASSED.")


if __name__ == "__main__":
    main()
