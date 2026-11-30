"""Model Performance page view."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification"


def render() -> None:
    """Render the Model Performance page."""
    st.title("KNN Model Performance & Optimization")

    metrics_path = OUTPUT_DIR / "metrics.json"
    grid_path = OUTPUT_DIR / "grid_metrics.csv"
    cm_path = OUTPUT_DIR / "confusion_matrix.png"
    acc_plot_path = OUTPUT_DIR / "accuracy_vs_k.png"

    if metrics_path.is_file():
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        c2.metric("Weighted Precision", f"{metrics['precision_weighted']:.4f}")
        c3.metric("Weighted Recall", f"{metrics['recall_weighted']:.4f}")
        c4.metric("Weighted F1-Score", f"{metrics['f1_weighted']:.4f}")
        st.caption(f"Baseline model configuration: K = {metrics['k']}, Metric = {metrics['metric']}")
    else:
        st.warning("metrics.json not found. Run python src/classification/train_knn.py first.")

    st.divider()
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("K-Value & Distance Metric Comparison")
        if acc_plot_path.is_file():
            st.image(str(acc_plot_path), use_container_width=True)
        if grid_path.is_file():
            grid_df = pd.read_csv(grid_path)
            st.dataframe(grid_df, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Confusion Matrix (Fashion-MNIST)")
        if cm_path.is_file():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.info("confusion_matrix.png not found.")

    st.divider()
    st.subheader("Performance Analysis")
    st.markdown(
        """
        - **Feature Representation:** Using 144-dimensional Histogram of Oriented Gradients (HOG) descriptors on 28×28 grayscale images captures edge and silhouette geometry cleanly for KNN.
        - **Distance Metric Comparison:** Manhattan (L1) distance outperformed Euclidean (L2) in the expanded Phase 3 grid. The selected baseline is **K = 11** with Manhattan distance (**84.00%** validation accuracy).
        - **Limitations of Fashion-MNIST:** Images are 28×28 grayscale and isolated on plain backgrounds, so real-world full-body photographs require garment region detection and color-aware visual features for product matching.
        """
    )
