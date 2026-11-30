"""Image Analysis page view."""

import streamlit as st


def render() -> None:
    """Render the Image Analysis page."""
    st.title("Image Analysis & KNN Classification")

    if "analyzed_items" not in st.session_state:
        st.info("Please upload an outfit photo on the Home page first.")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Photograph")
        st.image(st.session_state["uploaded_image"], use_container_width=True)
    with col2:
        st.subheader("Detected Clothing Regions")
        st.image(st.session_state["annotated_image"], use_container_width=True)

    st.divider()
    st.subheader("Detected Items & KNN Classification Results")

    items = st.session_state["analyzed_items"]
    for item in items:
        c1, c2, c3 = st.columns([1, 2.2, 2])
        with c1:
            st.image(str(item["crop_path"]), width=140)
        with c2:
            st.markdown(f"**Item #{item['item_id']} — {item['region_label']}**")
            det_conf = item.get("confidence", 0) or 0
            st.write(f"Detector: **{item['detector']}** (conf: {det_conf:.0%})")
            st.write(f"Bounding Box: `{item['bbox']}`")
            if "dominant_color" in item:
                col_conf = item.get("color_confidence", 0) or 0
                st.write(
                    f"Detected Color: **{item['dominant_color']}** "
                    f"(confidence: {col_conf:.0%})"
                )
        with c3:
            st.metric("KNN Predicted Category", item["predicted_category"])
            # Show raw KNN vote confidence (probability across all 10 classes)
            knn_conf = item.get("confidence")
            if knn_conf is not None and knn_conf > 0:
                st.write(f"KNN Neighbor Vote Confidence: **{knn_conf:.1%}**")
            else:
                st.write("KNN Neighbor Vote Confidence: *region-constrained*")
            st.write(f"Search Query: **{item['search_query']}**")

            # Optionally show top-3 probability breakdown
            raw_probs = item.get("raw_probs", {})
            if raw_probs:
                top3 = sorted(raw_probs.items(), key=lambda x: x[1], reverse=True)[:3]
                prob_lines = " | ".join(f"{k}: {v:.1%}" for k, v in top3)
                st.caption(f"Top probabilities: {prob_lines}")

        st.divider()
