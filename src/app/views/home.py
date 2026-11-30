"""Home page view for FashionFind AI."""

from pathlib import Path

import streamlit as st

from src.classification.predict import classify_garment, load_knn_classifier
from src.detection.clothing_detector import detect_and_crop
from src.product_search.catalog_query import (
    detect_color_with_confidence,
    generate_search_query,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TMP_DIR = PROJECT_ROOT / "data" / "processed" / "session_uploads"

# Weight file paths
YOLO_WEIGHTS = PROJECT_ROOT / "data" / "raw" / "yolov5" / "yolov5s.pt"
YOLO_U_WEIGHTS = PROJECT_ROOT / "data" / "raw" / "yolov5" / "yolov5su.pt"
POSE_WEIGHTS = PROJECT_ROOT / "data" / "raw" / "yolov5" / "yolov8n-pose.pt"


def _run_analysis_pipeline(image_path: Path) -> None:
    """Run clothing detection and KNN classification on the uploaded outfit."""
    crops_dir = TMP_DIR / "crops"

    # Try pose model first, fall back to object detection
    pose_w = POSE_WEIGHTS if POSE_WEIGHTS.is_file() else None
    yolo_w = YOLO_U_WEIGHTS if YOLO_U_WEIGHTS.is_file() else (
        YOLO_WEIGHTS if YOLO_WEIGHTS.is_file() else None
    )

    crops, annotated_path = detect_and_crop(
        image_path,
        crops_dir,
        yolo_weights=yolo_w,
        pose_weights=pose_w,
    )
    knn_model = load_knn_classifier()

    analyzed_items = []
    for item in crops:
        # 1. Detect color first so it feeds into KNN tiebreaking
        color_name, color_conf = detect_color_with_confidence(item["crop_path"])

        # 2. Classify with region label AND detected color for color-guided tiebreaking
        cls_res = classify_garment(
            item["crop_path"],
            knn_model=knn_model,
            region_label=item["region_label"],
            detected_color=color_name,
        )

        # 3. Build a smarter search query using color + category + region hint
        query = generate_search_query(
            item["crop_path"],
            cls_res["predicted_category"],
            region_label=item["region_label"],
        )

        analyzed_items.append({
            **item,
            **cls_res,
            "dominant_color": color_name,
            "color_confidence": color_conf,
            "search_query": query,
        })

    st.session_state["uploaded_image"] = str(image_path)
    st.session_state["annotated_image"] = str(annotated_path)
    st.session_state["analyzed_items"] = analyzed_items
    st.session_state["selected_item_idx"] = 0


def render() -> None:
    """Render the Home page."""
    st.title("FashionFind AI")
    st.subheader("Intelligent Outfit Recognition, Visual Product Search & Price Comparison Using KNN")

    st.markdown(
        """
        **How it works:**
        1. **Upload** a full-body outfit photograph below.
        2. **Image Analysis:** Detects individual clothing items using YOLOv8 Pose, identifies their
           dominant color, and classifies each item using our **K-Nearest Neighbors (KNN)** classifier.
        3. **Product Search & Price Comparison:** Tap any detected item to find visually similar real
           products via **KNN visual search**, compare clearly labelled local catalog prices, and open
           retailer search pages on Amazon, Flipkart, Myntra, and more.
        4. **Model Performance:** Inspect KNN accuracy, precision, recall, F1-score, K-value
           comparisons, and the confusion matrix.
        """
    )

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    uploaded_file = st.file_uploader(
        "Upload an outfit photograph (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded_file is not None:
        upload_path = TMP_DIR / "uploaded_outfit.png"
        upload_path.write_bytes(uploaded_file.read())
        with st.spinner("Detecting garments with YOLOv8 Pose, analyzing colors, and running KNN classification..."):
            _run_analysis_pipeline(upload_path)
        st.success("Outfit analyzed! Open **Image Analysis** or **Product Search & Price Comparison** from the sidebar.")
        st.image(str(upload_path), caption="Uploaded Outfit Photograph", width=360)
