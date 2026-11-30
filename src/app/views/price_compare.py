"""Product Search & Price Comparison — Circle-to-Search style UI.

Workflow:
  Left panel → Annotated outfit + clickable item buttons (Circle-to-Search)
  Right panel → KNN visual matches (category-filtered) → catalog images,
                local demo prices sorted low→high, retailer search links
"""

import pandas as pd
import streamlit as st

from src.product_search.catalog_query import (
    compare_prices_for_matches,
    get_live_shopping_links,
)
from src.product_catalog.paths import resolve_catalog_image_path
from src.similarity.knn_index import query_by_image


def render() -> None:
    """Render the Circle-to-Search Product Search & Price Comparison page."""
    st.title("Product Search & Price Comparison")
    st.caption(
        "Tap any detected item from your outfit photo to find visually similar products "
        "via KNN. Catalog prices are local demo values; retailer buttons open permitted search pages."
    )
    st.warning(
        "Price comparison source: local sample catalog. These are not verified live retailer prices "
        "or guaranteed offers. Use the retailer search buttons to check current availability and pricing.",
        icon="⚠️",
    )

    if "analyzed_items" not in st.session_state:
        st.info("Please upload an outfit photograph on the Home page first.")
        return

    items = st.session_state["analyzed_items"]
    if not items:
        st.warning("No clothing items were detected. Please try a different photograph.")
        return

    if "selected_item_idx" not in st.session_state or st.session_state["selected_item_idx"] >= len(items):
        st.session_state["selected_item_idx"] = 0

    left_col, right_col = st.columns([1.1, 2.4], gap="large")

    # ──────────────────────────────────────────────────
    # Left Panel: Outfit image + item selector buttons
    # ──────────────────────────────────────────────────
    with left_col:
        st.subheader("Your Outfit")
        if "annotated_image" in st.session_state:
            st.image(st.session_state["annotated_image"], use_container_width=True)

        st.markdown("**Tap an item to search:**")
        for idx, item in enumerate(items):
            is_active = idx == st.session_state["selected_item_idx"]
            btn_type = "primary" if is_active else "secondary"
            label = f"Item #{item['item_id']}: {item['region_label']} ({item['predicted_category']})"
            if st.button(label, key=f"circle_item_{idx}", type=btn_type, use_container_width=True):
                st.session_state["selected_item_idx"] = idx
                st.rerun()

        # Selected item preview
        selected_item = items[st.session_state["selected_item_idx"]]
        st.divider()
        c_img, c_meta = st.columns([1, 1.6])
        with c_img:
            st.image(str(selected_item["crop_path"]), use_container_width=True)
        with c_meta:
            st.markdown(f"**{selected_item['predicted_category']}**")
            if "dominant_color" in selected_item:
                confidence_pct = selected_item.get("color_confidence", 0)
                st.write(f"Color: **{selected_item['dominant_color']}** ({confidence_pct:.0%})")
            st.write(f"Search: *{selected_item['search_query']}*")

    # ──────────────────────────────────────────────────
    # Right Panel: KNN matches + local catalog prices
    # ──────────────────────────────────────────────────
    with right_col:
        selected_item = items[st.session_state["selected_item_idx"]]
        query = selected_item["search_query"]
        category = selected_item["predicted_category"]

        # Sort control
        sort_by = st.radio(
            "Sort by",
            options=["Price: Lowest to Highest", "Price: Highest to Lowest", "Similarity: Highest to Lowest"],
            horizontal=True,
            index=0,
        )
        low_to_high = sort_by == "Price: Lowest to Highest"

        # ── Live Market Search ──
        st.subheader(f"Retailer Search: *{query}*")
        st.caption("Search links open retailer search pages; this app does not claim live listing prices.")
        query_links = get_live_shopping_links(query, sort_low_to_high=low_to_high)
        q_cols = st.columns(len(query_links))
        for col, entry in zip(q_cols, query_links):
            with col:
                st.link_button(entry["platform"], entry["url"], use_container_width=True)

        st.divider()

        # ── KNN Visual Matches ──
        st.subheader("KNN Similar Products & Price Comparison")

        try:
            sim_df = query_by_image(
                selected_item["crop_path"],
                top_n=8,
                category_filter=category,          # ← category-aware KNN
            )
            listings: pd.DataFrame = compare_prices_for_matches(
                sim_df,
                predicted_category=category,
                sort_by=sort_by,
            )
        except Exception as e:
            st.error(f"Could not load product catalog: {e}")
            return

        if listings.empty:
            st.warning("No matching products found in the catalog. The catalog may need to be refreshed.")
            return

        # Cheapest badge (within the local catalog only)
        cheapest_row = listings.loc[listings["price"].idxmin()]
        cheapest_links = get_live_shopping_links(cheapest_row["product_name"], sort_low_to_high=True)
        cheapest_link_url = cheapest_links[0]["url"] if cheapest_links else "#"
        st.success(
            f"Cheapest Local Catalog Match: **{cheapest_row['product_name']}** "
            f"— ₹{cheapest_row['price']:.2f} (demo value)  "
            f"[Open →]({cheapest_link_url})"
        )

        # Product cards — catalog images, local demo prices, retail search links
        for _, row in listings.iterrows():
            with st.container(border=True):
                p_img, p_info, p_links = st.columns([1, 2.2, 1.8])

                with p_img:
                    img_path = resolve_catalog_image_path(str(row.get("image_path", "")))
                    if img_path.is_file():
                        st.image(str(img_path), use_container_width=True)
                    else:
                        st.markdown("*No image*")

                with p_info:
                    is_cheapest = bool(row.get("is_cheapest", False))
                    badge = " 🏷️ CHEAPEST" if is_cheapest else ""
                    st.markdown(f"**{row['product_name']}**{badge}")
                    sim_pct = row.get("similarity_score", 0)
                    st.write(f"Demo Price: **₹{row['price']:.2f}** | KNN Similarity: **{sim_pct:.1%}**")
                    st.caption(f"Category: {row['category']} | Platform: {row['platform']}")

                with p_links:
                    # Direct product page + live search on other platforms
                    direct_url = str(row.get("link", "#"))
                    st.link_button(
                        f"Buy on {row['platform']}",
                        direct_url,
                        use_container_width=True,
                    )
                    # Also show 2 other platforms
                    other_links = [l for l in query_links if l["platform"] != row["platform"]][:2]
                    for entry in other_links:
                        st.link_button(
                            f"Search {entry['platform']}",
                            entry["url"],
                            use_container_width=True,
                        )
