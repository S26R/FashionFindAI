"""Visual Search page view using KNN Nearest Neighbors."""

import pandas as pd
import streamlit as st

from src.similarity.feature_extractor import FASHION_MNIST_LABELS
from src.product_catalog.paths import resolve_catalog_image_path
from src.similarity.knn_index import query_by_image


def render() -> None:
    """Render the Visual Search page."""
    st.title("KNN Visual Product Search")

    if "analyzed_items" not in st.session_state:
        st.info("Please upload an outfit photo (or load the sample outfit) on the **Home** page first.")
        return

    items = st.session_state["analyzed_items"]
    top_n = st.sidebar.slider("Top-N Similar Products", min_value=3, max_value=10, value=5)
    category_mode = st.sidebar.selectbox(
        "Category Filter",
        options=["Auto (Predicted Category)", "All"] + FASHION_MNIST_LABELS,
        index=0,
    )

    for item in items:
        active_filter = (
            item["predicted_category"]
            if category_mode == "Auto (Predicted Category)"
            else (None if category_mode == "All" else category_mode)
        )

        st.subheader(
            f"Item #{item['item_id']}: {item['region_label']} "
            f"(KNN Class: {item['predicted_category']})"
        )
        col_query, col_matches = st.columns([1, 4])

        with col_query:
            st.image(str(item["crop_path"]), caption=f"Query: {item['search_query']}", width=150)

        matches: pd.DataFrame = query_by_image(
            item["crop_path"],
            top_n=top_n,
            category_filter=active_filter,
        )

        with col_matches:
            if matches.empty:
                st.warning(f"No catalog products found matching category '{active_filter}'.")
            else:
                cards_per_row = 5
                for start in range(0, len(matches), cards_per_row):
                    row_matches = matches.iloc[start:start + cards_per_row]
                    cols = st.columns(len(row_matches))
                    for idx, (_, row) in enumerate(row_matches.iterrows()):
                        with cols[idx]:
                            st.image(str(resolve_catalog_image_path(row["image_path"])), use_container_width=True)
                            st.markdown(f"**{row['product_name']}**")
                            st.caption(f"Category: {row['category']}")
                            st.caption(
                                f"Similarity: {row['similarity_score']:.3f} "
                                f"| Dist: {row['distance']:.3f}"
                            )

        st.divider()
