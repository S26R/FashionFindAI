"""Streamlit entry point for FashionFind AI."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.views import analysis, home, model_performance, price_compare, visual_search


st.set_page_config(
    page_title="FashionFind AI",
    page_icon="👕",
    layout="wide",
)

# Global CSS: pointer cursor everywhere + hide copy-link icon on headings
st.markdown(
    """
    <style>
    /* Pointer cursor on all interactive controls */
    [data-baseweb="select"] *,
    [data-baseweb="select"] input,
    [role="radiogroup"] label,
    [role="radiogroup"] label *,
    .stButton button,
    .stLinkButton a,
    .stRadio label,
    .stSelectbox div,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label *,
    .stFileUploader label {
        cursor: pointer !important;
        caret-color: transparent !important;
    }

    /* Remove the copy-link anchor icon that appears on hover over headings */
    h1 a, h2 a, h3 a, h4 a, h5 a, h6 a {
        display: none !important;
    }
    .stMarkdown h1 a,
    .stMarkdown h2 a,
    .stMarkdown h3 a {
        display: none !important;
    }
    /* Hide the anchor/link icon added by Streamlit next to headers */
    [data-testid="stMarkdownContainer"] .anchor-link {
        display: none !important;
    }
    .stApp [data-testid="StyledLinkIconContainer"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = {
    "Home": home.render,
    "Image Analysis": analysis.render,
    "Visual Search": visual_search.render,
    "Product Search & Price Comparison": price_compare.render,
    "Model Performance": model_performance.render,
}

st.sidebar.title("FashionFind AI")
st.sidebar.caption("KNN-Powered Fashion Discovery")
selected_page = st.sidebar.radio("Navigation", list(PAGES.keys()))
PAGES[selected_page]()
