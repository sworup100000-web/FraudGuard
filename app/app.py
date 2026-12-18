import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(
    page_title="FraudGuard | Transaction Monitoring",
    page_icon="🛡️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from predictor import (
    MODEL_FILES,
    FEATURE_COLUMNS,
    TRANSACTION_TYPES,
    load_model,
    predict_transaction,
    scale_features
)

DATA_FILE = ROOT / "dataset" / "processed" / "fraudguard_sample.csv"
REPORTS = ROOT / "reports"

THEME_BASE = st.get_option("theme.base") or "dark"
DARK_MODE = THEME_BASE == "dark"

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

MAX_UPLOAD_ROWS = 10000


# =====================================================
# GLOBAL STYLING
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    font-family: 'Inter', Arial, sans-serif !important;
}

.stApp p,
.stApp label,
.stApp input,
.stApp textarea,
.stApp button,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"] {
    font-family: 'Inter', Arial, sans-serif !important;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.fg-brand-title,
.fg-section-title,
.fg-result-title,
.fg-explorer-title,
.fg-filter-heading,
.fg-table-caption,
.fg-download-title {
    font-family: 'Space Grotesk', Arial, sans-serif !important;
    font-weight: 700 !important;
}

.stApp button,
.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stWidgetLabel"],
.fg-table thead th,
.fg-section-title,
.fg-result-title,
.fg-explorer-title,
.fg-filter-heading,
.fg-table-caption,
.fg-download-title,
.fg-record-count {
    font-weight: 700 !important;
}

.stApp {
    background-color: #0e1117;
    color: #f0f2f6;
}

.block-container {
    padding-top: 1rem !important;
    max-width: 1450px;
}

header[data-testid="stHeader"],
[data-testid="stToolbar"],
#MainMenu,
footer {
    display: none !important;
}

section[data-testid="stSidebar"] {
    display: none !important;
}

/* TOP LOADING LINE */

.fg-top-loader {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 100vw !important;
    height: 3px !important;
    z-index: 2147483647 !important;
    pointer-events: none !important;
    overflow: hidden !important;
    background: transparent !important;
    animation: fg-loader-fade 1.2s ease 0.15s forwards;
}

.fg-top-loader::after {
    content: "";
    position: absolute;
    top: 0;
    left: -38%;
    width: 38%;
    height: 3px;
    background: linear-gradient(
        90deg,
        transparent 0%,
        #007f9e 20%,
        #00b8d9 50%,
        #42d9ff 75%,
        #ffffff 100%
    );
    box-shadow:
        0 0 8px rgba(66, 217, 255, 0.9),
        0 0 16px rgba(0, 217, 255, 0.55);
    animation: fg-top-loading 0.9s ease-in-out 1 forwards;
}

@keyframes fg-top-loading {
    0% { left: -38%; }
    100% { left: 100%; }
}

@keyframes fg-loader-fade {
    0%, 75% { opacity: 1; }
    100% { opacity: 0; }
}

/* EXPANDERS */

[data-testid="stExpander"] {
    border: 1px solid #35516e !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

[data-testid="stExpander"] summary {
    display: flex !important;
    align-items: center !important;
    min-height: 48px !important;
    padding: 10px 16px !important;
    gap: 12px !important;
}

[data-testid="stExpander"] summary p {
    font-family: 'Inter', Arial, sans-serif !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    line-height: 1.5 !important;
    white-space: normal !important;
    overflow-wrap: break-word !important;
    margin: 0 !important;
    flex: 1 1 auto !important;
}

[data-testid="stExpander"] summary svg {
    flex: 0 0 auto !important;
    width: 18px !important;
    height: 18px !important;
}

[data-testid="stExpander"] details {
    width: 100% !important;
}

[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    padding: 12px 16px !important;
}

/* NAVIGATION */

div[class*="st-key-nav_"] {
    width: 100% !important;
}

div[class*="st-key-nav_"] button {
    width: 100% !important;
    min-height: 52px !important;
    border-radius: 12px !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    background: #1b304a !important;
    color: #d5e9f8 !important;
    border: 1px solid #35516e !important;
    transition: all 0.2s ease !important;
}

div[class*="st-key-nav_"] button:hover {
    background: #075985 !important;
    color: #ffffff !important;
    border: 1px solid #42d9ff !important;
    box-shadow: 0 0 18px rgba(0, 217, 255, 0.4) !important;
    transform: translateY(-3px) !important;
}

div[class*="st-key-nav_"] button[kind="primary"] {
    background: linear-gradient(135deg, #007f9e, #00b8d9) !important;
    color: #ffffff !important;
    border: 1px solid #42d9ff !important;
    box-shadow: 0 0 16px rgba(0, 217, 255, 0.35) !important;
}

div[class*="st-key-nav_"] button[kind="primary"]:hover {
    background: linear-gradient(135deg, #009fbd, #20d5f5) !important;
    box-shadow: 0 0 24px rgba(0, 217, 255, 0.55) !important;
}

/* METRIC CARDS */

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172b45, #203b5c) !important;
    border: 1px solid #00d9ff !important;
    border-radius: 20px !important;
    padding: 22px !important;
    box-shadow: 0 0 12px rgba(0, 217, 255, 0.22) !important;
    transition: all 0.25s ease;
}

div[data-testid="stMetric"]:hover {
    border-color: #65f0ff !important;
    box-shadow: 0 0 24px rgba(0, 217, 255, 0.5) !important;
    transform: translateY(-4px);
}

div[data-testid="stMetricLabel"] {
    color: #b9d7ec !important;
    font-size: 14px !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 30px !important;
    font-weight: 700 !important;
}

/* CHART CARDS */

div[class*="st-key-chart_"] {
    border-radius: 22px !important;
    padding: 12px 15px 5px 15px !important;
    margin: 10px 0 24px 0 !important;
    overflow: hidden !important;
    transition: all 0.25s ease !important;
}

div[class*="st-key-chart_"]:hover {
    transform: translateY(-3px);
}

/* TABLES */

.fg-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid rgba(0, 217, 255, 0.45);
    border-radius: 16px;
    margin: 12px 0 22px 0;
    background: #101b2b;
    box-shadow: 0 6px 24px rgba(0, 180, 255, 0.12);
}

.fg-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 13px;
    color: #eaf6ff;
}

.fg-table thead th {
    background: linear-gradient(135deg, #007f9e, #075985);
    color: #ffffff;
    padding: 16px 18px;
    text-align: left;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 0.4px;
    white-space: nowrap;
    border-bottom: 3px solid #00e5ff;
}

.fg-table tbody td {
    background: #14243a;
    color: #eaf6ff;
    padding: 14px 18px;
    border-bottom: 1px solid #29415b;
    white-space: nowrap;
    transition: background 0.2s ease;
}

.fg-table tbody tr:nth-child(even) td {
    background: #1b304a;
}

.fg-table tbody tr:hover td {
    background: #075985;
    color: #ffffff;
}

.fg-table tbody tr:last-child td {
    border-bottom: none;
}

/* INPUT LABELS */

.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label,
.stApp [data-testid="stForm"] label {
    color: #c5d9ec !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    letter-spacing: 0.2px !important;
}

.stApp [data-testid="stSelectbox"],
.stApp [data-testid="stNumberInput"],
.stApp [data-testid="stMultiSelect"],
.stApp [data-testid="stSlider"] {
    margin-bottom: 14px !important;
}

/* SELECTBOXES */

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] {
    background: transparent !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: linear-gradient(135deg, #172b45, #203b5c) !important;
    border: 1px solid #42617f !important;
    border-radius: 12px !important;
    min-height: 50px !important;
    box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.2) !important;
    transition: all 0.2s ease !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div:hover {
    border-color: #42d9ff !important;
    box-shadow: 0 0 12px rgba(0, 217, 255, 0.15) !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within > div {
    border-color: #42d9ff !important;
    box-shadow:
        0 0 0 2px rgba(66, 217, 255, 0.12),
        0 0 16px rgba(0, 217, 255, 0.2) !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] span {
    color: #ffffff !important;
    font-weight: 600 !important;
}

.stApp [data-testid="stSelectbox"] [data-baseweb="select"] svg {
    fill: #42d9ff !important;
    color: #42d9ff !important;
}

/* NUMBER INPUTS */

.stApp [data-testid="stNumberInput"] {
    background: transparent !important;
}

.stApp [data-testid="stNumberInput"] [data-baseweb="input"] {
    background: linear-gradient(135deg, #172b45, #203b5c) !important;
    border: 1px solid #42617f !important;
    border-radius: 12px !important;
    min-height: 50px !important;
    box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.2) !important;
    transition: all 0.2s ease !important;
}

.stApp [data-testid="stNumberInput"] [data-baseweb="input"] > div {
    background: transparent !important;
}

.stApp [data-testid="stNumberInput"] [data-baseweb="input"]:focus-within {
    border-color: #42d9ff !important;
    box-shadow:
        0 0 0 2px rgba(66, 217, 255, 0.12),
        0 0 16px rgba(0, 217, 255, 0.2) !important;
}

.stApp [data-testid="stNumberInput"] input {
    background: transparent !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}

.stApp [data-testid="stNumberInput"] button {
    background: linear-gradient(135deg, #203b5c, #294b6d) !important;
    color: #42d9ff !important;
    border: none !important;
    border-left: 1px solid #42617f !important;
    border-radius: 0 !important;
    transition: all 0.2s ease !important;
}

.stApp [data-testid="stNumberInput"] button:hover {
    background: #087f9e !important;
    color: #ffffff !important;
}

.stApp [data-testid="stNumberInput"] button:active {
    background: #007f9e !important;
}

/* MULTISELECT */

.stApp [data-testid="stMultiSelect"] [data-baseweb="select"] {
    background: transparent !important;
}

.stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background: linear-gradient(135deg, #172b45, #203b5c) !important;
    border: 1px solid #42617f !important;
    border-radius: 12px !important;
    min-height: 50px !important;
    box-shadow: none !important;
    transition: all 0.2s ease !important;
}

.stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div:hover,
.stApp [data-testid="stMultiSelect"] [data-baseweb="select"]:focus-within > div {
    border-color: #42d9ff !important;
    box-shadow: 0 0 14px rgba(0, 217, 255, 0.18) !important;
}

.stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] {
    background: #075985 !important;
    border: 1px solid #087f9e !important;
    border-radius: 8px !important;
}

.stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] span {
    color: #ffffff !important;
    font-weight: 600 !important;
}

.stApp [data-testid="stMultiSelect"] input {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* DROPDOWNS */

body [data-baseweb="popover"],
body [data-baseweb="menu"],
body [role="listbox"] {
    background: #14243a !important;
    border: 1px solid #087f9e !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

body [role="option"] {
    background: #14243a !important;
    color: #eaf6ff !important;
    padding: 12px 15px !important;
    font-size: 14px !important;
    transition: background 0.15s ease !important;
}

body [role="option"]:hover {
    background: #075985 !important;
    color: #ffffff !important;
}

body [role="option"][aria-selected="true"] {
    background: #075985 !important;
    color: #42d9ff !important;
    font-weight: 600 !important;
}

/* SLIDER */

.stApp [data-testid="stSlider"] [data-baseweb="slider"] {
    padding-top: 10px !important;
}

.stApp [data-testid="stSlider"] [role="slider"] {
    background: #42d9ff !important;
    border: 2px solid #ffffff !important;
    box-shadow: 0 0 10px rgba(0, 217, 255, 0.4) !important;
}

.stApp [data-testid="stSlider"] [data-testid="stTickBar"] {
    background: #35516e !important;
}

.stApp [data-testid="stSlider"] [data-baseweb="slider"] > div {
    background-color: #35516e !important;
}

.stApp [data-testid="stSlider"] [data-testid="stThumbValue"] {
    color: #42d9ff !important;
}

/* FORM BUTTON */

[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #007f9e, #00b8d9) !important;
    color: #ffffff !important;
    border: 1px solid #42d9ff !important;
    border-radius: 12px !important;
    min-height: 52px !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px;
    box-shadow: 0 0 15px rgba(0, 217, 255, 0.2);
    transition: all 0.2s ease;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(90deg, #009fbd, #20d5f5) !important;
    box-shadow: 0 0 24px rgba(0, 217, 255, 0.45);
    transform: translateY(-2px);
}

.stButton button {
    border-radius: 10px;
}

/* TRANSACTION ANALYSIS */

.fg-section {
    background: linear-gradient(135deg, #172b45, #1b304a);
    border: 1px solid #00b8d9;
    border-radius: 14px;
    padding: 15px 18px;
    margin: 8px 0 18px 0;
}

.fg-section-title {
    color: #42d9ff;
    font-size: 17px;
    font-weight: 700;
}

.fg-section-subtitle {
    color: #aab8c8;
    font-size: 12px;
    margin-top: 5px;
}

/* RESULT PANEL */

.fg-result {
    background: linear-gradient(135deg, #14243a, #1b304a);
    border: 1px solid #00d9ff;
    border-radius: 18px;
    padding: 22px;
    margin: 12px 0 20px 0;
    box-shadow: 0 0 18px rgba(0, 217, 255, 0.13);
}

.fg-result-label {
    color: #9fb6ca;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.3px;
    text-transform: uppercase;
}

.fg-result-title {
    color: #ffffff;
    font-size: 24px;
    font-weight: 700;
    margin-top: 8px;
}

.fg-result-description {
    color: #b7c7d8;
    font-size: 13px;
    margin-top: 8px;
}

.fg-result-high {
    border-color: #ff5b65;
    box-shadow: 0 0 20px rgba(255, 75, 85, 0.16);
}

.fg-result-medium {
    border-color: #ffb84d;
    box-shadow: 0 0 20px rgba(255, 184, 77, 0.13);
}

.fg-result-low {
    border-color: #00d99a;
    box-shadow: 0 0 20px rgba(0, 217, 154, 0.13);
}

.small-note {
    color: #9ca3af;
    font-size: 13px;
}

/* DATASET EXPLORER */

.fg-explorer-header {
    background: linear-gradient(120deg, #14243a, #203b5c);
    border: 1px solid #087f9e;
    border-radius: 18px;
    padding: 24px;
    margin: 10px 0 22px 0;
    box-shadow: 0 0 18px rgba(0, 217, 255, 0.12);
}

.fg-explorer-title {
    color: #42d9ff;
    font-size: 30px;
    font-weight: 700;
}

.fg-explorer-subtitle {
    color: #b4c7d9;
    font-size: 14px;
    margin-top: 7px;
}

.fg-filter-panel {
    background: linear-gradient(145deg, #111c2b, #172b45);
    border: 1px solid #29445f;
    border-radius: 16px;
    padding: 20px;
    margin: 10px 0 20px 0;
}

.fg-filter-heading {
    color: #42d9ff;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 5px;
}

.fg-filter-description {
    color: #9fb6ca;
    font-size: 12px;
    margin-bottom: 15px;
}

.fg-table-caption {
    color: #42d9ff;
    font-size: 18px;
    font-weight: 700;
    margin: 20px 0 10px 0;
}

.fg-download-panel {
    background: linear-gradient(135deg, #14243a, #1b304a);
    border: 1px solid #087f9e;
    border-radius: 16px;
    padding: 20px;
    margin-top: 22px;
}

.fg-download-title {
    color: #42d9ff;
    font-size: 17px;
    font-weight: 700;
}

.fg-download-description {
    color: #b4c7d9;
    font-size: 13px;
    margin: 6px 0 12px 0;
}

[data-testid="stDownloadButton"] button {
    background: linear-gradient(90deg, #007f9e, #00b8d9) !important;
    color: white !important;
    border: 1px solid #42d9ff !important;
    border-radius: 12px !important;
    min-height: 46px;
    font-weight: 700 !important;
}

[data-testid="stDownloadButton"] button:hover {
    background: linear-gradient(90deg, #009fbd, #20d5f5) !important;
    box-shadow: 0 0 18px rgba(0, 217, 255, 0.3);
}

.fg-record-count {
    color: #42d9ff;
    font-size: 13px;
    font-weight: 700;
}

.stApp input::placeholder {
    color: #8298ae !important;
}

.stApp input:focus {
    outline: none !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] section {
    background: linear-gradient(135deg, #172b45, #203b5c) !important;
    border: 1px dashed #42d9ff !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploader"] section button {
    background: #075985 !important;
    color: #ffffff !important;
    border: 1px solid #42d9ff !important;
    border-radius: 9px !important;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# CHART CARD THEMING
# =====================================================

if DARK_MODE:
    st.markdown("""
    <style>
    div[class*="st-key-chart_"] {
        background:
            radial-gradient(
                circle at top right,
                rgba(0, 184, 217, 0.13),
                transparent 45%
            ),
            linear-gradient(145deg, #111c2b, #172b45) !important;
        border: 1px solid rgba(0, 217, 255, 0.42) !important;
        box-shadow:
            0 8px 28px rgba(0, 0, 0, 0.28),
            0 0 18px rgba(0, 184, 217, 0.09),
            inset 0 1px 0 rgba(255, 255, 255, 0.045) !important;
    }

    div[class*="st-key-chart_"]:hover {
        border-color: rgba(66, 217, 255, 0.8) !important;
        box-shadow:
            0 12px 32px rgba(0, 0, 0, 0.35),
            0 0 24px rgba(0, 217, 255, 0.18),
            inset 0 1px 0 rgba(255, 255, 255, 0.07) !important;
    }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    div[class*="st-key-chart_"] {
        background:
            radial-gradient(
                circle at top right,
                rgba(0, 184, 217, 0.07),
                transparent 45%
            ),
            linear-gradient(145deg, #ffffff, #f0f8ff) !important;
        border: 1px solid rgba(0, 127, 158, 0.28) !important;
        box-shadow:
            0 8px 26px rgba(15, 60, 90, 0.09),
            0 0 16px rgba(0, 184, 217, 0.06),
            inset 0 1px 0 rgba(255, 255, 255, 0.9) !important;
    }

    div[class*="st-key-chart_"]:hover {
        border-color: rgba(0, 127, 158, 0.55) !important;
        box-shadow:
            0 12px 30px rgba(15, 60, 90, 0.13),
            0 0 20px rgba(0, 184, 217, 0.12) !important;
    }
    </style>
    """, unsafe_allow_html=True)


# =====================================================
# TOP LOADER CONTROLLER
# =====================================================

navigation_loader = st.empty()

if st.session_state.get("navigation_loading", False):
    navigation_loader.markdown(
        '<div class="fg-top-loader"></div>',
        unsafe_allow_html=True
    )


# =====================================================
# DATA LOADING
# =====================================================

@st.cache_data
def load_dataset():
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE)

    fallback = ROOT / "dataset" / "processed" / "test_data.csv"

    if fallback.exists():
        return pd.read_csv(fallback)

    return pd.DataFrame()


@st.cache_data
def load_report(filename):
    path = REPORTS / filename

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


def find_column(df, names):
    lookup = {str(c).lower(): c for c in df.columns}

    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def show_metric(label, value):
    st.metric(label, value)


def render_table(data):
    """Render a static DataFrame as a styled HTML table."""

    if data.empty:
        st.info("No table data available.")
        return

    html = data.to_html(
        index=False,
        classes="fg-table",
        border=0,
        escape=True
    )

    st.markdown(
        f'<div class="fg-table-wrap">{html}</div>',
        unsafe_allow_html=True
    )


def prepare_batch_features(uploaded_df):
    """
    Validate uploaded transaction data and build the exact feature
    structure expected by the trained FraudGuard models.
    """

    data = uploaded_df.copy()

    data.columns = [str(column).strip() for column in data.columns]

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing_columns)
        )

    if data.empty:
        raise ValueError("The uploaded CSV contains no transaction records.")

    if len(data) > MAX_UPLOAD_ROWS:
        raise ValueError(
            f"The uploaded CSV contains {len(data):,} rows. "
            f"The maximum allowed is {MAX_UPLOAD_ROWS:,} rows."
        )

    if data[REQUIRED_COLUMNS].isnull().any().any():
        invalid_columns = data[REQUIRED_COLUMNS].columns[
            data[REQUIRED_COLUMNS].isnull().any()
        ].tolist()

        raise ValueError(
            "Missing values were found in: " + ", ".join(invalid_columns)
        )

    numeric_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[numeric_columns].isnull().any().any():
        invalid_columns = data[numeric_columns].columns[
            data[numeric_columns].isnull().any()
        ].tolist()

        raise ValueError(
            "Non-numeric or missing values found in: "
            + ", ".join(invalid_columns)
        )

    if not np.isfinite(data[numeric_columns].to_numpy()).all():
        raise ValueError("The CSV contains infinite or invalid numeric values.")

    if (data[numeric_columns] < 0).any().any():
        raise ValueError(
            "Negative values are not allowed in transaction input columns."
        )

    if (data["step"] < 1).any():
        raise ValueError("Transaction step must be at least 1.")

    data["type"] = data["type"].astype(str).str.strip().str.upper()

    invalid_types = sorted(
        set(data["type"].unique()) - set(TRANSACTION_TYPES)
    )

    if invalid_types:
        raise ValueError(
            "Unsupported transaction type(s): "
            + ", ".join(invalid_types)
            + ". Allowed types: "
            + ", ".join(TRANSACTION_TYPES)
        )

    if "isFraud" in data.columns:
        labels = pd.to_numeric(data["isFraud"], errors="coerce")

        if labels.isnull().any():
            raise ValueError(
                "The optional isFraud column must contain only 0 or 1."
            )

        if not labels.isin([0, 1]).all():
            raise ValueError(
                "The optional isFraud column must contain only 0 or 1."
            )

        data["isFraud"] = labels.astype(int)

    features = data[REQUIRED_COLUMNS].copy()

    features["balance_error_orig"] = (
        features["oldbalanceOrg"]
        - features["amount"]
        - features["newbalanceOrig"]
    )

    features["balance_error_dest"] = (
        features["oldbalanceDest"]
        + features["amount"]
        - features["newbalanceDest"]
    )

    for transaction_type in TRANSACTION_TYPES:
        features[f"type_{transaction_type}"] = (
            features["type"] == transaction_type
        ).astype(int)

    features = features[FEATURE_COLUMNS].astype(float)

    # Apply the same scaler used during model training.
    features = scale_features(features)

    return data, features


def predict_batch(model_name, features):
    """Run predictions for the complete uploaded batch."""

    model = load_model(model_name)

    predictions = model.predict(features).astype(int)
    probabilities = model.predict_proba(features)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"{model_name} does not provide a fraud class probability."
        )

    fraud_index = classes.index(1)
    fraud_probabilities = probabilities[:, fraud_index]

    risk_levels = np.select(
        [
            fraud_probabilities >= 0.7,
            fraud_probabilities >= 0.3
        ],
        [
            "High",
            "Medium"
        ],
        default="Low"
    )

    return predictions, fraud_probabilities, risk_levels


# =====================================================
# REUSABLE GRAPH STYLING
# =====================================================

def render_chart(fig, key, height=350):
    """Render a Plotly chart inside a premium themed card."""

    if DARK_MODE:
        text_color = "#eaf6ff"
        muted_color = "#a9bfd2"
        grid_color = "rgba(148, 163, 184, 0.16)"
        hover_bg = "#14243a"
        accent_color = "#42d9ff"
    else:
        text_color = "#23384d"
        muted_color = "#60758a"
        grid_color = "rgba(71, 85, 105, 0.14)"
        hover_bg = "#ffffff"
        accent_color = "#087f9e"

    fig.update_layout(
        template="plotly_dark" if DARK_MODE else "plotly_white",
        height=height,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, Arial, sans-serif",
            color=text_color,
            size=12
        ),
        title=dict(
            font=dict(
                family="Space Grotesk, Arial, sans-serif",
                size=17,
                color=accent_color
            ),
            x=0.03,
            xanchor="left"
        ),
        margin=dict(
            l=22,
            r=22,
            t=65,
            b=25
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(
                family="Inter, Arial, sans-serif",
                color=muted_color
            )
        ),
        hoverlabel=dict(
            bgcolor=hover_bg,
            font=dict(
                family="Inter, Arial, sans-serif",
                color=text_color
            ),
            bordercolor=accent_color
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        color=muted_color,
        linecolor=grid_color
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=grid_color,
        zeroline=False,
        color=muted_color
    )

    with st.container(key=key):
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "displayModeBar": False,
                "responsive": True
            }
        )


df = load_dataset()


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div style="
    display:flex;
    align-items:center;
    padding:15px 22px;
    background:#161b22;
    border:1px solid #303b4b;
    border-radius:14px;
    margin-bottom:18px;
">
    <span class="fg-brand-title" style="
        font-size:26px;
        font-weight:700;
        color:#42d9ff;
    ">🛡️ FRAUDGUARD</span>
</div>
""", unsafe_allow_html=True)


# =====================================================
# NAVIGATION
# =====================================================

if "main_navigation" not in st.session_state:
    st.session_state.main_navigation = "Overview"

nav_items = [
    ("Overview", "nav_overview"),
    ("Transaction Analysis", "nav_transaction"),
    ("Model Performance", "nav_performance"),
    ("Dataset Explorer", "nav_explorer"),
    ("CSV Batch Detection", "nav_batch")
]

nav_columns = st.columns(5, gap="small")

for column, (label, key) in zip(nav_columns, nav_items):

    with column:
        with st.container(key=key):

            selected = st.session_state.main_navigation == label

            if st.button(
                label,
                key=f"button_{key}",
                type="primary" if selected else "secondary",
                use_container_width=True
            ):
                st.session_state.main_navigation = label
                st.session_state.navigation_loading = True
                st.rerun()

page = st.session_state.main_navigation

st.divider()


# =====================================================
# OVERVIEW
# =====================================================

if page == "Overview":

    st.title("🛡️ FraudGuard Dashboard")

    st.write(
        "AI-powered monitoring and analysis of financial transactions."
    )

    st.caption(
        "Dataset analytics are based on the available processed PaySim sample."
    )

    if df.empty:
        st.error(
            "Processed dataset not found. Check the dataset/processed folder."
        )

    else:
        fraud_col = find_column(df, ["isFraud", "fraud"])
        amount_col = find_column(df, ["amount"])

        total = len(df)

        fraud_count = (
            int(df[fraud_col].sum()) if fraud_col else 0
        )

        normal_count = total - fraud_count

        fraud_rate = (
            fraud_count / total * 100 if total else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            show_metric("Total Transactions", f"{total:,}")

        with c2:
            show_metric("Fraud Transactions", f"{fraud_count:,}")

        with c3:
            show_metric("Legitimate Transactions", f"{normal_count:,}")

        with c4:
            show_metric("Fraud Rate", f"{fraud_rate:.3f}%")

        st.subheader("Transaction Dataset")

        left, right = st.columns(2)

        with left:

            if fraud_col:

                counts = df[fraud_col].value_counts().sort_index()

                chart_data = pd.DataFrame({
                    "Class": [
                        "Legitimate" if str(x) == "0" else "Fraud"
                        for x in counts.index
                    ],
                    "Transactions": counts.values
                })

                fig = px.pie(
                    chart_data,
                    names="Class",
                    values="Transactions",
                    hole=0.58,
                    title="Fraud vs Legitimate Transactions",
                    color="Class",
                    color_discrete_map={
                        "Legitimate": "#00c896",
                        "Fraud": "#ff5b65"
                    }
                )

                fig.update_traces(
                    textposition="inside",
                    textinfo="percent",
                    marker=dict(
                        line=dict(
                            color="#14243a" if DARK_MODE else "#ffffff",
                            width=3
                        )
                    ),
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "Transactions: %{value:,}<br>"
                        "Share: %{percent}<extra></extra>"
                    )
                )

                render_chart(
                    fig,
                    key="chart_fraud_distribution",
                    height=350
                )

            else:
                st.info(
                    "Fraud labels are not available in this dataset file."
                )

        with right:

            if amount_col:

                fig = px.histogram(
                    df,
                    x=amount_col,
                    nbins=40,
                    title="Transaction Amount Distribution",
                    color_discrete_sequence=["#00b8d9"],
                    opacity=0.88
                )

                fig.update_traces(
                    marker_line_width=0,
                    hovertemplate=(
                        "Amount: %{x:,.2f}<br>"
                        "Transactions: %{y:,}<extra></extra>"
                    )
                )

                render_chart(
                    fig,
                    key="chart_amount_distribution",
                    height=350
                )

        st.subheader("Recent Dataset Records")

        render_table(df.head(10))


# =====================================================
# TRANSACTION ANALYSIS
# =====================================================

elif page == "Transaction Analysis":

    st.markdown("""
    <div style="margin-bottom:22px;">
        <div style="font-size:30px;font-weight:700;color:#42d9ff;">
            Transaction Risk Analysis
        </div>
        <div style="font-size:14px;color:#9ca3af;margin-top:6px;">
            Configure transaction details and evaluate potential fraud risk.
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("transaction_form"):

        st.markdown("""
        <div class="fg-section">
            <div class="fg-section-title">
                ⚙️ Analysis Configuration
            </div>
            <div class="fg-section-subtitle">
                Choose the machine learning model and transaction category.
            </div>
        </div>
        """, unsafe_allow_html=True)

        config1, config2 = st.columns(2)

        with config1:
            model_name = st.selectbox(
                "Select Machine Learning Model",
                list(MODEL_FILES.keys())
            )

        with config2:
            transaction_type = st.selectbox(
                "Transaction Type",
                TRANSACTION_TYPES,
                index=TRANSACTION_TYPES.index("TRANSFER")
            )

            st.caption(
                "PaySim fraud examples occur in CASH_OUT and TRANSFER. "
                "Select the actual transaction type when analysing a transaction."
            )

        st.markdown("---")

        left, right = st.columns(2, gap="large")

        with left:

            st.markdown("""
            <div class="fg-section">
                <div class="fg-section-title">
                    💳 Transaction Details
                </div>
                <div class="fg-section-subtitle">
                    Transaction timing and monetary value.
                </div>
            </div>
            """, unsafe_allow_html=True)

            step = st.number_input(
                "Transaction Step",
                min_value=1,
                value=100
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=1000.0,
                step=100.0,
                format="%.2f"
            )

        with right:

            st.markdown("""
            <div class="fg-section">
                <div class="fg-section-title">
                    🏦 Account Balances
                </div>
                <div class="fg-section-subtitle">
                    Sender and receiver account information.
                </div>
            </div>
            """, unsafe_allow_html=True)

            old_org = st.number_input(
                "Sender Old Balance",
                min_value=0.0,
                value=5000.0,
                step=100.0,
                format="%.2f"
            )

            new_org = st.number_input(
                "Sender New Balance",
                min_value=0.0,
                value=4000.0,
                step=100.0,
                format="%.2f"
            )

            old_dest = st.number_input(
                "Receiver Old Balance",
                min_value=0.0,
                value=2000.0,
                step=100.0,
                format="%.2f"
            )

            new_dest = st.number_input(
                "Receiver New Balance",
                min_value=0.0,
                value=3000.0,
                step=100.0,
                format="%.2f"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "🔍  ANALYZE TRANSACTION",
            use_container_width=True
        )

    if submitted:

        try:

            result = predict_transaction(
                model_name,
                step,
                amount,
                old_org,
                new_org,
                old_dest,
                new_dest,
                transaction_type
            )

            probability = float(result["fraud_probability"])
            prediction = result["prediction"]
            risk = str(result["risk_level"])

            st.divider()

            st.markdown("""
            <div style="font-size:24px;font-weight:700;color:#42d9ff;
                        margin-bottom:12px;">
                Analysis Result
            </div>
            """, unsafe_allow_html=True)

            if int(prediction) == 1:

                result_title = "⚠️ Potential Fraud Detected"
                result_description = (
                    "The selected model classified this transaction "
                    "as potentially fraudulent."
                )
                result_class = "fg-result-high"

            else:

                result_title = "✓ Legitimate Transaction"
                result_description = (
                    "The selected model classified this transaction "
                    "as legitimate."
                )

                if risk.lower() == "high":
                    result_class = "fg-result-high"
                elif risk.lower() == "medium":
                    result_class = "fg-result-medium"
                else:
                    result_class = "fg-result-low"

            st.markdown(f"""
            <div class="fg-result {result_class}">
                <div class="fg-result-label">
                    Model Prediction
                </div>
                <div class="fg-result-title">
                    {result_title}
                </div>
                <div class="fg-result-description">
                    {result_description}
                </div>
            </div>
            """, unsafe_allow_html=True)

            a, b, c = st.columns(3)

            with a:
                st.metric(
                    "Fraud Probability",
                    f"{probability * 100:.2f}%"
                )

            with b:
                st.metric(
                    "Risk Level",
                    risk
                )

            with c:
                st.metric(
                    "Selected Model",
                    model_name
                )

            st.markdown("**Fraud Probability Indicator**")

            st.progress(
                max(0.0, min(1.0, probability))
            )

            st.caption(
                "This is an educational prediction using a model trained "
                "on synthetic PaySim data. It is not a real banking decision."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# =====================================================
# MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.title("Model Performance Evaluation")

    st.write(
        "Comparison of the trained machine learning classifiers."
    )

    comparison = load_report("model_comparison.csv")

    if comparison.empty:

        st.warning(
            "model_comparison.csv was not found in the reports folder."
        )

    else:

        st.subheader("Model Comparison")

        render_table(comparison)

        numeric = comparison.select_dtypes(include="number")

        if not numeric.empty:

            model_col = find_column(
                comparison,
                ["Model", "Model Name", "Classifier"]
            )

            if model_col:

                metric_options = [
                    c for c in numeric.columns
                    if c.lower() in [
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "f1_score",
                        "roc_auc",
                        "pr_auc"
                    ]
                ]

                if metric_options:

                    selected_metrics = st.multiselect(
                        "Metrics to compare",
                        metric_options,
                        default=metric_options[:min(4, len(metric_options))]
                    )

                    if selected_metrics:

                        chart_df = comparison[
                            [model_col] + selected_metrics
                        ].melt(
                            id_vars=model_col,
                            var_name="Metric",
                            value_name="Score"
                        )

                        fig = px.bar(
                            chart_df,
                            x=model_col,
                            y="Score",
                            color="Metric",
                            barmode="group",
                            title="Classifier Performance Comparison",
                            color_discrete_sequence=[
                                "#00b8d9",
                                "#00d99a",
                                "#ffb84d",
                                "#a78bfa",
                                "#ff6b81",
                                "#60a5fa"
                            ]
                        )

                        fig.update_traces(
                            marker_line_width=0,
                            opacity=0.92
                        )

                        render_chart(
                            fig,
                            key="chart_model_comparison",
                            height=400
                        )

    with st.expander("Feature Importance"):

        report = load_report("feature_importance.csv")

        if report.empty:
            st.info("Feature importance report not found.")

        else:
            render_table(report)

    with st.expander("Feature Ablation Results"):

        report = load_report("feature_ablation_results.csv")

        if report.empty:
            st.info("Feature ablation report not found.")

        else:
            render_table(report)

    with st.expander("Mutual Information Scores"):

        report = load_report("mutual_information_scores.csv")

        if report.empty:
            st.info("Mutual information report not found.")

        else:
            render_table(report)

    with st.expander("Scaling Comparison"):

        report = load_report("scaling_comparison_report.csv")

        if report.empty:
            st.info("Scaling report not found.")

        else:
            render_table(report)


# =====================================================
# DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":

    st.markdown("""
    <div class="fg-explorer-header">
        <div class="fg-explorer-title">
            📂 Dataset Explorer
        </div>
        <div class="fg-explorer-subtitle">
            Explore, filter and inspect processed PaySim transaction records.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if df.empty:

        st.error("No processed dataset was found.")

    else:

        fraud_col = find_column(df, ["isFraud", "fraud"])
        amount_col = find_column(df, ["amount"])
        type_col = find_column(df, ["type", "transaction_type"])

        st.caption(
            f"Dataset dimensions: {df.shape[0]:,} rows × {df.shape[1]} columns"
        )

        st.markdown("""
        <div class="fg-filter-panel">
            <div class="fg-filter-heading">
                ⚙️ Dataset Filters
            </div>
            <div class="fg-filter-description">
                Narrow down transaction records using the available filters.
            </div>
        </div>
        """, unsafe_allow_html=True)

        filter1, filter2 = st.columns(2, gap="large")

        with filter1:

            if fraud_col:

                choice = st.selectbox(
                    "Fraud Classification",
                    ["All Transactions", "Legitimate", "Fraud"],
                    key="explorer_fraud_filter"
                )

            else:

                choice = "All Transactions"
                st.info("Fraud labels are unavailable.")

        with filter2:

            if type_col:

                transaction_types = ["All Types"] + sorted(
                    df[type_col].dropna().astype(str).unique().tolist()
                )

                selected_type = st.selectbox(
                    "Transaction Type",
                    transaction_types,
                    key="explorer_type_filter"
                )

            else:

                selected_type = "All Types"
                st.info("Transaction type information is unavailable.")

        mask = pd.Series(True, index=df.index)

        if fraud_col:

            if choice == "Legitimate":
                mask &= df[fraud_col] == 0

            elif choice == "Fraud":
                mask &= df[fraud_col] == 1

        if type_col and selected_type != "All Types":
            mask &= df[type_col].astype(str) == selected_type

        st.markdown("""
        <div class="fg-filter-panel">
            <div class="fg-filter-heading">
                💰 Transaction Amount Range
            </div>
            <div class="fg-filter-description">
                Adjust the range to display transactions within a specific value.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if amount_col:

            min_amount = float(df[amount_col].min())
            max_amount = float(df[amount_col].max())

            if max_amount > min_amount:

                amount_range = st.slider(
                    "Select amount range",
                    min_value=min_amount,
                    max_value=max_amount,
                    value=(min_amount, max_amount),
                    format="%.2f",
                    key="explorer_amount_filter"
                )

                mask &= df[amount_col].between(
                    amount_range[0],
                    amount_range[1]
                )

            else:

                st.caption("All transactions have the same amount.")

        filtered = df.loc[mask]

        matching_records = len(filtered)

        st.markdown(f"""
        <div class="fg-filter-panel">
            <div class="fg-filter-heading">
                📊 Filter Results
            </div>
            <div class="fg-record-count">
                {matching_records:,} matching records found
            </div>
            <div class="fg-filter-description">
                Out of {len(df):,} total dataset records.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="fg-table-caption">
            📋 Transaction Records
        </div>
        """, unsafe_allow_html=True)

        display_limit = st.selectbox(
            "Records to display",
            [10, 25, 50, 100, 500],
            index=2,
            key="explorer_display_limit"
        )

        if filtered.empty:

            st.warning("No transactions match the selected filters.")

        else:

            render_table(filtered.head(display_limit))

            if matching_records > display_limit:

                st.caption(
                    f"Showing {display_limit:,} of {matching_records:,} "
                    "matching records. Download the CSV to access all results."
                )

        st.markdown("""
        <div class="fg-download-panel">
            <div class="fg-download-title">
                ⬇️ Export Filtered Dataset
            </div>
            <div class="fg-download-description">
                Download all records matching your selected filters as a CSV file.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.download_button(
            label="⬇️ DOWNLOAD FILTERED DATASET",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="fraudguard_filtered_transactions.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=filtered.empty
        )


# =====================================================
# CSV BATCH DETECTION
# =====================================================

elif page == "CSV Batch Detection":

    st.markdown("""
    <div class="fg-explorer-header">
        <div class="fg-explorer-title">
            📁 CSV Batch Fraud Detection
        </div>
        <div class="fg-explorer-subtitle">
            Upload transaction records and evaluate multiple transactions
            using the trained FraudGuard machine learning models.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="fg-filter-panel">
        <div class="fg-filter-heading">
            📋 Required CSV Format
        </div>
        <div class="fg-filter-description">
            Your CSV must contain these seven transaction columns.
            An optional isFraud column can be included to evaluate predictions.
        </div>
    </div>
    """, unsafe_allow_html=True)

    template = pd.DataFrame({
        "step": [1, 2],
        "type": ["PAYMENT", "TRANSFER"],
        "amount": [1000.0, 5000.0],
        "oldbalanceOrg": [5000.0, 10000.0],
        "newbalanceOrig": [4000.0, 5000.0],
        "oldbalanceDest": [2000.0, 3000.0],
        "newbalanceDest": [3000.0, 8000.0],
        "isFraud": [0, 1]
    })

    template_col, info_col = st.columns([1, 2])

    with template_col:
        st.download_button(
            label="⬇️ DOWNLOAD CSV TEMPLATE",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="fraudguard_batch_template.csv",
            mime="text/csv",
            use_container_width=True
        )

    with info_col:
        st.markdown("""
        <div class="fg-filter-description" style="margin-top:8px;">
            Maximum upload size: 10,000 transaction rows.<br>
            Accepted transaction types: CASH_IN, CASH_OUT, DEBIT,
            PAYMENT and TRANSFER.<br>
            The optional isFraud column must contain 0 or 1.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    upload_col, model_col = st.columns([1.4, 1])

    with upload_col:

        uploaded_file = st.file_uploader(
            "Upload Transaction CSV",
            type=["csv"],
            key="batch_csv_upload",
            help="Upload a CSV containing the required transaction columns."
        )

    with model_col:

        batch_model = st.selectbox(
            "Select Machine Learning Model",
            list(MODEL_FILES.keys()),
            key="batch_model_selector"
        )

    if uploaded_file is not None:

        try:

            uploaded_data = pd.read_csv(uploaded_file)

            st.markdown("""
            <div class="fg-filter-panel">
                <div class="fg-filter-heading">
                    📄 Uploaded File Information
                </div>
            </div>
            """, unsafe_allow_html=True)

            info1, info2, info3 = st.columns(3)

            with info1:
                st.metric("Uploaded Rows", f"{len(uploaded_data):,}")

            with info2:
                st.metric("Uploaded Columns", len(uploaded_data.columns))

            with info3:
                st.metric(
                    "Actual Labels",
                    "Available" if "isFraud" in uploaded_data.columns
                    else "Not Provided"
                )

            with st.expander("Preview Uploaded CSV"):
                st.dataframe(
                    uploaded_data.head(10),
                    use_container_width=True,
                    hide_index=True
                )

            st.markdown("---")

            run_batch = st.button(
                "🛡️ RUN BATCH FRAUD DETECTION",
                type="primary",
                use_container_width=True,
                key="run_batch_detection"
            )

            if run_batch:

                try:

                    with st.spinner(
                        "Validating transactions and running predictions..."
                    ):

                        validated_data, batch_features = (
                            prepare_batch_features(uploaded_data)
                        )

                        predictions, probabilities, risk_levels = (
                            predict_batch(batch_model, batch_features)
                        )

                        results = validated_data.copy()

                        results["predicted_isFraud"] = predictions
                        results["fraud_probability"] = probabilities
                        results["fraud_probability_percent"] = (
                            probabilities * 100
                        ).round(2)
                        results["risk_level"] = risk_levels
                        results["prediction_result"] = np.where(
                            predictions == 1,
                            "Fraud",
                            "Legitimate"
                        )

                    st.session_state.batch_results = results
                    st.session_state.batch_model_used = batch_model

                    st.success(
                        "Batch prediction completed successfully!"
                    )

                except Exception as error:
                    st.session_state.pop("batch_results", None)
                    st.error(f"Batch prediction failed: {error}")

        except Exception as error:

            st.error(
                f"Unable to read the uploaded CSV. "
                f"Please check the file format. Details: {error}"
            )

    if "batch_results" in st.session_state:

        results = st.session_state.batch_results
        model_used = st.session_state.batch_model_used

        st.divider()

        st.markdown("""
        <div style="font-size:26px;font-weight:700;color:#42d9ff;
                    margin-bottom:15px;">
            Batch Detection Results
        </div>
        """, unsafe_allow_html=True)

        total_rows = len(results)
        fraud_predictions = int(
            (results["predicted_isFraud"] == 1).sum()
        )
        legitimate_predictions = total_rows - fraud_predictions
        fraud_percentage = (
            fraud_predictions / total_rows * 100 if total_rows else 0
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        with metric1:
            st.metric("Total Transactions", f"{total_rows:,}")

        with metric2:
            st.metric("Predicted Fraud", f"{fraud_predictions:,}")

        with metric3:
            st.metric("Predicted Legitimate", f"{legitimate_predictions:,}")

        with metric4:
            st.metric("Fraud Detection Rate", f"{fraud_percentage:.2f}%")

        st.caption(f"Predictions generated using: {model_used}")

        chart_left, chart_right = st.columns(2)

        with chart_left:

            distribution = pd.DataFrame({
                "Classification": ["Fraud", "Legitimate"],
                "Transactions": [
                    fraud_predictions,
                    legitimate_predictions
                ]
            })

            fig = px.pie(
                distribution,
                names="Classification",
                values="Transactions",
                hole=0.58,
                title="Predicted Fraud Distribution",
                color="Classification",
                color_discrete_map={
                    "Fraud": "#ff5b65",
                    "Legitimate": "#00c896"
                }
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent"
            )

            render_chart(
                fig,
                key="chart_batch_distribution",
                height=350
            )

        with chart_right:

            risk_counts = (
                results["risk_level"]
                .value_counts()
                .reindex(["High", "Medium", "Low"], fill_value=0)
                .reset_index()
            )

            risk_counts.columns = ["Risk Level", "Transactions"]

            fig = px.bar(
                risk_counts,
                x="Risk Level",
                y="Transactions",
                title="Transaction Risk Distribution",
                color="Risk Level",
                color_discrete_map={
                    "High": "#ff5b65",
                    "Medium": "#ffb84d",
                    "Low": "#00c896"
                }
            )

            fig.update_traces(
                marker_line_width=0,
                opacity=0.9
            )

            render_chart(
                fig,
                key="chart_batch_risk",
                height=350
            )

        # Evaluate predictions only when actual labels are supplied.

        if "isFraud" in results.columns:

            actual = results["isFraud"].astype(int)
            predicted = results["predicted_isFraud"].astype(int)

            accuracy = accuracy_score(actual, predicted)
            precision = precision_score(
                actual, predicted, zero_division=0
            )
            recall = recall_score(
                actual, predicted, zero_division=0
            )
            f1 = f1_score(
                actual, predicted, zero_division=0
            )

            st.markdown("""
            <div class="fg-filter-panel">
                <div class="fg-filter-heading">
                    🎯 Model Evaluation Against Actual Labels
                </div>
                <div class="fg-filter-description">
                    These metrics compare the model predictions with
                    the isFraud labels provided in the uploaded CSV.
                </div>
            </div>
            """, unsafe_allow_html=True)

            if total_rows < 100:
                st.warning(
                    f"These evaluation metrics are based on only "
                    f"{total_rows:,} transactions. A small sample can "
                    "produce 100% scores and should not be treated as "
                    "evidence of real-world model performance."
                )

            eval1, eval2, eval3, eval4 = st.columns(4)

            with eval1:
                st.metric("Accuracy", f"{accuracy * 100:.2f}%")

            with eval2:
                st.metric("Precision", f"{precision * 100:.2f}%")

            with eval3:
                st.metric("Recall", f"{recall * 100:.2f}%")

            with eval4:
                st.metric("F1-Score", f"{f1 * 100:.2f}%")

            comparison = pd.DataFrame({
                "Actual": actual.map({
                    0: "Legitimate",
                    1: "Fraud"
                }),
                "Predicted": predicted.map({
                    0: "Legitimate",
                    1: "Fraud"
                })
            })

            confusion = pd.crosstab(
                comparison["Actual"],
                comparison["Predicted"],
                rownames=["Actual"],
                colnames=["Predicted"],
                dropna=False
            ).reindex(
                index=["Legitimate", "Fraud"],
                columns=["Legitimate", "Fraud"],
                fill_value=0
            )

            confusion_display = confusion.reset_index()

            st.subheader("Confusion Matrix")
            render_table(confusion_display)

        else:

            st.info(
                "No isFraud column was provided. Predictions were generated "
                "successfully, but evaluation metrics cannot be calculated "
                "without actual labels."
            )

        st.markdown("""
        <div class="fg-table-caption">
            📋 Batch Prediction Records
        </div>
        """, unsafe_allow_html=True)

        result_filter = st.selectbox(
            "Filter prediction results",
            [
                "All Transactions",
                "Fraud Only",
                "Legitimate Only"
            ],
            key="batch_result_filter"
        )

        if result_filter == "Fraud Only":
            display_results = results[
                results["predicted_isFraud"] == 1
            ]

        elif result_filter == "Legitimate Only":
            display_results = results[
                results["predicted_isFraud"] == 0
            ]

        else:
            display_results = results

        st.caption(
            f"Displaying {len(display_results):,} of {total_rows:,} "
            "predicted transactions."
        )

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("""
        <div class="fg-download-panel">
            <div class="fg-download-title">
                ⬇️ Export Batch Prediction Results
            </div>
            <div class="fg-download-description">
                Download the original transaction records with the
                model predictions, fraud probabilities and risk levels.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.download_button(
            label="⬇️ DOWNLOAD PREDICTION RESULTS",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="fraudguard_batch_predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_batch_results"
        )

        st.caption(
            "FraudGuard is an academic demonstration using models trained "
            "on synthetic PaySim data. Predictions are not real banking "
            "decisions."
        )


# =====================================================
# SIDEBAR FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "FraudGuard is an academic demonstration, "
    "not a production fraud detection service."
)


# =====================================================
# LOADER STATE CLEANUP
# =====================================================

# Do not empty navigation_loader here.
# The CSS animation handles the fade-out.

if st.session_state.get("navigation_loading", False):
    st.session_state.navigation_loading = False