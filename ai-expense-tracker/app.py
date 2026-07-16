import hashlib
import re

import pandas as pd
import streamlit as st

from doc_processing import analyze_invoices, clear_cache, process_invoices
from model_gateway import invoke_llm

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Expense Tracker",
    page_icon="🏛️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "df" not in st.session_state:
    st.session_state.df = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "processed_hashes" not in st.session_state:
    st.session_state.processed_hashes = set()
if "budget_total" not in st.session_state:
    st.session_state.budget_total = 5000
if "budget_office_supplies" not in st.session_state:
    st.session_state.budget_office_supplies = 2000
if "budget_equipment" not in st.session_state:
    st.session_state.budget_equipment = 1500
if "budget_services" not in st.session_state:
    st.session_state.budget_services = 800
if "budget_utilities" not in st.session_state:
    st.session_state.budget_utilities = 700


# ---------------------------------------------------------------------------
# Helper: MD5
# ---------------------------------------------------------------------------
def _file_md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


# ---------------------------------------------------------------------------
# Helper: generate summary
# ---------------------------------------------------------------------------
def generate_summary(df: pd.DataFrame) -> str:
    total_amount = df["Amount"].sum()
    num_items = len(df)

    cat_breakdown = (
        df.groupby("Category")["Amount"]
        .sum()
        .sort_values(ascending=False)
    )
    cat_lines = ", ".join(
        f"{cat}: ${amt:,.2f}" for cat, amt in cat_breakdown.items()
    )

    vendor_totals = df.groupby("Vendor")["Amount"].sum().sort_values(ascending=False)
    top_vendor = vendor_totals.index[0] if len(vendor_totals) > 0 else "N/A"
    top_vendor_amount = vendor_totals.iloc[0] if len(vendor_totals) > 0 else 0.0

    doc_breakdown = (
        df.groupby("Doc Type")["Amount"]
        .sum()
        .sort_values(ascending=False)
    )
    doc_lines = ", ".join(
        f"{dt}: ${amt:,.2f}" for dt, amt in doc_breakdown.items()
    )

    date_range_str = "unknown date range"
    avg_daily_str = ""
    try:
        dates = pd.to_datetime(df["Date"], errors="coerce").dropna()
        if len(dates) > 0:
            min_date = dates.min().strftime("%Y-%m-%d")
            max_date = dates.max().strftime("%Y-%m-%d")
            date_range_str = f"{min_date} to {max_date}"
            num_days = max((dates.max() - dates.min()).days, 1)
            avg_daily = total_amount / num_days
            avg_daily_str = f"Average daily spend: ${avg_daily:,.2f}."
    except Exception:
        pass

    prompt = (
        "You are a professional expense analyst. "
        "Write exactly 3 short sentences. "
        "Do not use markdown, bullet points, headers, bold text, or any special formatting. "
        "Do not add preamble, commentary, self-evaluation, or revision notes. "
        "Return plain text only.\n\n"
        f"Expense data summary:\n"
        f"- Total spend: ${total_amount:,.2f} over {num_items} line items ({date_range_str})\n"
        f"- Category breakdown: {cat_lines}\n"
        f"- Document type breakdown: {doc_lines}\n"
        f"- Top vendor: {top_vendor} (${top_vendor_amount:,.2f})\n"
        f"- {avg_daily_str}\n\n"
        "Write exactly 3 sentences covering:\n"
        "1. Total spend and date range.\n"
        "2. Largest spending category and top vendor.\n"
        "3. One specific actionable recommendation to reduce costs.\n"
        "Do not restate every number. Plain text only."
    )

    raw = invoke_llm(prompt, max_new_tokens=300)

    cleaned = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", raw)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*]\s+", "", cleaned, flags=re.MULTILINE)
    summary = cleaned.strip()
    return summary


# ---------------------------------------------------------------------------
# Design tokens — light mode only
# ---------------------------------------------------------------------------
BG_PAGE    = "#EEF0F8"
BG_CARD    = "#FFFFFF"
BG_INPUT   = "#FFFFFF"

TX_PRIMARY   = "#1E0A4A"
TX_SECONDARY = "#5B4A9B"
TX_MUTED     = "#8878C0"

BD_CARD   = "#D8D0F5"
BD_UPLOAD = "#A78BFA"

CLR_PURPLE = "#7C5CD8"
CLR_BLUE   = "#3B82D4"
CLR_TEAL   = "#0EA5E9"
CLR_RED    = "#EF4444"
CLR_AMBER  = "#F59E0B"
CLR_GREEN  = "#10B981"

# ---------------------------------------------------------------------------
# CSS — light mode
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ── Base ───────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: #EEF0F8 !important;
    color: #1E0A4A !important;
}
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent !important; }
.main .block-container { padding-top: 1.2rem !important; }

/* ── App surface backgrounds ────────────────────────────────────── */
[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"],
section.main > div,
.main {
    background-color: #EEF0F8 !important;
}

/* ── Global text — scoped only, never override component colours ── */
[data-testid="stAppViewContainer"] p {
    color: #1E0A4A;
}
/* Hero text must stay white — override any inherited dark colour */
.hero, .hero *, .hero h1, .hero p, .hero div,
.hero-left, .hero-right,
.hero-metric, .hero-metric-val, .hero-metric-lbl,
.hero-metric-strip {
    color: inherit;
}

/* ── Inputs ─────────────────────────────────────────────────────── */
.stNumberInput input,
.stTextInput input,
.stSelectbox select {
    background-color: #FFFFFF !important;
    color: #1E0A4A !important;
    border: 1.5px solid #D8D0F5 !important;
    border-radius: 8px !important;
}
.stNumberInput > div > div,
.stTextInput > div > div {
    background-color: #FFFFFF !important;
    border-radius: 8px !important;
    border: 1.5px solid #D8D0F5 !important;
}
.stNumberInput > div,
.stTextInput > div {
    background-color: transparent !important;
}

/* ── Labels ─────────────────────────────────────────────────────── */
.stNumberInput label,
.stTextInput label,
.stFileUploader label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #5B4A9B !important;
    font-weight: 600 !important;
}

/* ── Alerts ─────────────────────────────────────────────────────── */
[data-testid="stAlert"] { border-radius: 10px !important; }
[data-testid="stAlert"] p,
[data-testid="stAlert"] span { color: inherit !important; }
[data-testid="stInfo"] {
    background: #EDE9FE !important;
    border-left: 4px solid #7C5CD8 !important;
    border-radius: 10px !important;
    color: #1E0A4A !important;
}

/* ── Shimmer ────────────────────────────────────────────────────── */
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position:  200% center; }
}

/* ── Hero ───────────────────────────────────────────────────────── */
.hero {
    background: linear-gradient(135deg, #1E0A4A 0%, #3B1F8C 50%, #7C5CD8 100%);
    background-size: 200% auto;
    animation: shimmer 6s linear infinite;
    padding: 2.2rem 2.4rem;
    border-radius: 18px;
    margin-bottom: 1.4rem;
    color: #fff;
    border: 1px solid rgba(124,92,216,0.45);
    box-shadow: 0 8px 40px rgba(60,31,140,0.2);
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1.5rem;
}
.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(105deg, transparent 30%, rgba(255,255,255,0.07) 50%, transparent 70%);
    background-size: 200% 100%;
    animation: shimmer 3s linear infinite;
    pointer-events: none;
}
.hero-left { flex: 1; min-width: 0; }
.hero h1 {
    font-size: 2.1rem;
    font-weight: 800;
    margin: 0 0 0.35rem 0;
    color: #ffffff !important;
    letter-spacing: -0.025em;
    line-height: 1.15;
}
.hero p {
    font-size: 0.97rem;
    margin: 0 0 1rem 0;
    color: #C4B5F4 !important;
    line-height: 1.55;
    max-width: 440px;
}
.hero-metric-val { color: #ffffff !important; }
.hero-metric-lbl { color: rgba(196,181,244,0.75) !important; }
.hero-metric-strip {
    display: flex;
    gap: 1.4rem;
    flex-wrap: wrap;
    margin-top: 0.2rem;
}
.hero-metric { display: flex; flex-direction: column; gap: 0.05rem; }
.hero-metric-val {
    font-size: 1.15rem;
    font-weight: 800;
    color: #fff;
    line-height: 1.1;
}
.hero-metric-lbl {
    font-size: 0.68rem;
    font-weight: 600;
    color: rgba(196,181,244,0.75);
    text-transform: uppercase;
    letter-spacing: 0.07em;
}
.hero-right {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    align-items: flex-end;
    padding-top: 0.2rem;
    flex-shrink: 0;
}
.badge {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 20px;
    padding: 0.28rem 0.85rem;
    font-size: 0.76rem;
    color: #E9D5FF;
    font-weight: 500;
    white-space: nowrap;
}
.badge-blue {
    background: rgba(59,130,212,0.25);
    border-color: rgba(59,130,212,0.45);
    color: #BAE6FD;
}
.badge-teal {
    background: rgba(14,165,233,0.2);
    border-color: rgba(14,165,233,0.4);
    color: #7DD3FC;
}

/* ── Section titles ─────────────────────────────────────────────── */
.section-title {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #7C5CD8;
    margin: 1.5rem 0 0.65rem 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
.section-title::after {
    content: "";
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, #C4B5F4, transparent);
}

/* ── Metric cards ───────────────────────────────────────────────── */
.card {
    background: #FFFFFF;
    border: 1px solid #D8D0F5;
    border-radius: 14px;
    padding: 1.2rem 1.4rem 1rem 1.4rem;
    box-shadow: 0 2px 14px rgba(124,92,216,0.09);
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.15s, box-shadow 0.15s;
}
.card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 24px rgba(124,92,216,0.16);
}
.card-accent {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 14px 14px 0 0;
}
.card-accent-purple { background: linear-gradient(90deg, #7C5CD8, #9B7EF8); }
.card-accent-blue   { background: linear-gradient(90deg, #3B82D4, #60A5FA); }
.card-accent-teal   { background: linear-gradient(90deg, #0EA5E9, #38BDF8); }
.card-accent-violet { background: linear-gradient(90deg, #8B5CF6, #A78BFA); }
.metric-icon-wrap {
    position: absolute;
    top: 1rem; right: 1.1rem;
    width: 2.4rem; height: 2.4rem;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.15rem;
}
.icon-bg-purple { background: rgba(124,92,216,0.1); }
.icon-bg-blue   { background: rgba(59,130,212,0.1); }
.icon-bg-teal   { background: rgba(14,165,233,0.1); }
.icon-bg-violet { background: rgba(139,92,246,0.1); }
.metric-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: #5B4A9B;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 0.25rem;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #1E0A4A;
    letter-spacing: -0.025em;
    line-height: 1.1;
}
.metric-trend {
    font-size: 0.72rem;
    font-weight: 600;
    margin-top: 0.2rem;
    color: #8878C0;
}

/* ── Button strip (glass panel behind button row) ───────────────── */
.btn-strip {
    background: rgba(124,92,216,0.05);
    border: 1px solid rgba(124,92,216,0.2);
    border-radius: 16px;
    padding: 0.75rem 0.85rem 0.25rem 0.85rem;
    margin-bottom: 0.25rem;
    box-shadow: 0 2px 16px rgba(124,92,216,0.07);
}

/* ── Buttons ────────────────────────────────────────────────────── */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    padding: 0.55rem 0.9rem !important;
    transition: all 0.18s ease !important;
    letter-spacing: 0.01em !important;
    width: 100% !important;
    cursor: pointer !important;
}
/* Primary — Submit */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #7C5CD8 0%, #3B82D4 100%) !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 4px 18px rgba(124,92,216,0.45) !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #6B4CC8 0%, #2B72C4 100%) !important;
    box-shadow: 0 6px 24px rgba(124,92,216,0.6) !important;
    transform: translateY(-2px) !important;
}
/* Secondary — Analyze, Generate Summary, Clear All */
.stButton > button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #4A30A8 !important;
    border: 1.5px solid rgba(124,92,216,0.4) !important;
    box-shadow: 0 2px 8px rgba(124,92,216,0.1) !important;
}
.stButton > button[kind="secondary"]:hover {
    background: #F4F0FF !important;
    border-color: #7C5CD8 !important;
    color: #2D1880 !important;
    box-shadow: 0 4px 16px rgba(124,92,216,0.22) !important;
    transform: translateY(-2px) !important;
}
/* Disabled */
.stButton > button:disabled {
    background: rgba(196,181,244,0.15) !important;
    color: rgba(124,92,216,0.35) !important;
    border: 1.5px solid rgba(196,181,244,0.3) !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
}
/* Download / Export CSV */
.stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    background: #FFFFFF !important;
    color: #1D4ED8 !important;
    border: 1.5px solid rgba(59,130,212,0.45) !important;
    box-shadow: 0 2px 8px rgba(59,130,212,0.12) !important;
    transition: all 0.18s ease !important;
    width: 100% !important;
    padding: 0.55rem 0.9rem !important;
}
.stDownloadButton > button:hover {
    background: #EFF6FF !important;
    border-color: #3B82D4 !important;
    color: #1E3A8A !important;
    box-shadow: 0 4px 16px rgba(59,130,212,0.25) !important;
    transform: translateY(-2px) !important;
}

/* ── Button sublabel ────────────────────────────────────────────── */
.btn-sublabel {
    font-size: 0.67rem;
    color: #8878C0;
    text-align: center;
    margin-top: -0.4rem;
    padding-bottom: 0.3rem;
    line-height: 1.3;
}

/* ── Upload zone ────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed #A78BFA !important;
    border-radius: 14px !important;
    background: #F4F0FF !important;
    padding: 0.6rem !important;
    transition: all 0.2s !important;
    box-shadow: 0 1px 8px rgba(124,92,216,0.08) !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #7C5CD8 !important;
    background: #EDE8FF !important;
}
[data-testid="stFileUploaderDropzone"] { background: transparent !important; }
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small { color: #5B4A9B !important; }

/* ── Custom progress bar ────────────────────────────────────────── */
.prog-wrap {
    background: #EAE5FF;
    border-radius: 999px;
    height: 28px;
    overflow: hidden;
    position: relative;
    margin-bottom: 0.5rem;
    border: 1px solid #D8D0F5;
}
.prog-fill {
    height: 100%;
    border-radius: 999px;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 0.7rem;
    transition: width 0.4s ease;
    min-width: 2rem;
}
.prog-label {
    font-size: 0.75rem;
    font-weight: 700;
    color: #fff;
    white-space: nowrap;
}

/* ── Analytics header card ──────────────────────────────────────── */
.analytics-header {
    background: linear-gradient(135deg, #1E0A4A 0%, #3B1F8C 60%, #7C5CD8 100%);
    border-radius: 14px;
    padding: 1.1rem 1.6rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.8rem;
    border: 1px solid rgba(124,92,216,0.4);
    box-shadow: 0 4px 20px rgba(60,31,140,0.18);
}
.analytics-header h3 {
    color: #fff;
    font-size: 1.1rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.01em;
}
.analytics-header p {
    color: #C4B5F4;
    font-size: 0.8rem;
    margin: 0.15rem 0 0 0;
}

/* ── AI Summary card ────────────────────────────────────────────── */
.summary-card {
    background: #F0EBFF;
    border: 1px solid #C4B5F4;
    border-left: 4px solid #7C5CD8;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-top: 0.5rem;
}
.summary-card-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.7rem;
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #7C5CD8;
}
.summary-card-body {
    font-size: 0.95rem;
    line-height: 1.65;
    color: #1E0A4A;
    font-style: italic;
}

/* ── Sidebar ────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0618 0%, #1E0A4A 40%, #2D1070 100%) !important;
}
[data-testid="stSidebar"] * { color: #E9D5FF !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #ffffff !important; }
[data-testid="stSidebar"] .stNumberInput input,
[data-testid="stSidebar"] input[type="number"] {
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(196,181,244,0.35) !important;
    color: #ffffff !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] .stNumberInput > div { background: transparent !important; }
[data-testid="stSidebar"] .stNumberInput > div > div {
    background: rgba(255,255,255,0.08) !important;
    border-radius: 8px !important;
    border: 1px solid rgba(196,181,244,0.35) !important;
}
[data-testid="stSidebar"] hr { border-color: rgba(196,181,244,0.2) !important; }

/* ── Dataframe ──────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid #D8D0F5;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 12px rgba(124,92,216,0.07);
}

/* ── Native progress bars ───────────────────────────────────────── */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #7C5CD8, #3B82D4) !important;
    border-radius: 4px !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
        <div style="padding:0.8rem 0 1.2rem 0; text-align:center;">
            <div style="font-size:2rem; margin-bottom:0.25rem;">🏛️</div>
            <div style="font-size:1rem; font-weight:800; color:#ffffff;
                        letter-spacing:-0.01em; line-height:1.2;">
                AI Expense<br>Tracker
            </div>
            <div style="font-size:0.68rem; color:rgba(196,181,244,0.7);
                        margin-top:0.3rem; font-weight:500;">
                Powered by IBM watsonx.ai
            </div>
        </div>
        <hr style="border-color:rgba(196,181,244,0.2); margin:0 0 1rem 0;">
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.72rem;font-weight:700;text-transform:uppercase;"
                "letter-spacing:0.07em;color:rgba(196,181,244,0.7);margin-bottom:0.4rem;'>"
                "Total Department Budget</div>", unsafe_allow_html=True)
    st.session_state.budget_total = st.number_input(
        "Total ($)", label_visibility="collapsed",
        min_value=0, value=st.session_state.budget_total, step=100,
    )

    st.markdown("<hr style='border-color:rgba(196,181,244,0.2);margin:0.8rem 0;'>",
                unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.72rem;font-weight:700;text-transform:uppercase;"
                "letter-spacing:0.07em;color:rgba(196,181,244,0.7);margin-bottom:0.6rem;'>"
                "Per-Category Budgets</div>", unsafe_allow_html=True)

    _cat_config = [
        ("Office Supplies", "budget_office_supplies"),
        ("Equipment",       "budget_equipment"),
        ("Services",        "budget_services"),
        ("Utilities",       "budget_utilities"),
    ]
    _df_side = st.session_state.df
    for _cat_name, _cat_key in _cat_config:
        _cat_budget = st.session_state[_cat_key]
        _cat_spent = 0.0
        if _df_side is not None and not _df_side.empty and "Amount" in _df_side.columns:
            _cat_spent = float(_df_side[_df_side["Doc Type"] == _cat_name]["Amount"].sum())
        _ratio = (_cat_spent / _cat_budget) if _cat_budget > 0 else 0.0
        _dot = CLR_RED if _ratio > 1.0 else (CLR_AMBER if _ratio >= 0.8 else CLR_GREEN)
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.4rem;margin-bottom:0.15rem;">'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{_dot};flex-shrink:0;"></span>'
            f'<span style="font-size:0.8rem;color:#E9D5FF;font-weight:500;">{_cat_name}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.session_state[_cat_key] = st.number_input(
            f"{_cat_name} ($)", label_visibility="collapsed",
            min_value=0, value=st.session_state[_cat_key], step=100,
            key=f"input_{_cat_key}",
        )

# ---------------------------------------------------------------------------
# Live metric values for hero strip
# ---------------------------------------------------------------------------
_n_files  = len(st.session_state.processed_hashes)
_n_items  = len(st.session_state.df) if st.session_state.df is not None else 0
_total_amt = (
    float(st.session_state.df["Amount"].sum())
    if st.session_state.df is not None and "Amount" in st.session_state.df.columns
    else 0.0
)

# ---------------------------------------------------------------------------
# Hero banner
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
    <div class="hero-left">
        <h1>🏛️ AI Government<br>Expense Tracker</h1>
        <p>Upload PDF receipts and invoices — AI extracts, categorizes, and analyzes your expenses automatically.</p>
        <div class="hero-metric-strip">
            <div class="hero-metric">
                <div class="hero-metric-val">{_n_files}</div>
                <div class="hero-metric-lbl">Files Processed</div>
            </div>
            <div class="hero-metric">
                <div class="hero-metric-val">{_n_items}</div>
                <div class="hero-metric-lbl">Line Items</div>
            </div>
            <div class="hero-metric">
                <div class="hero-metric-val">${_total_amt:,.2f}</div>
                <div class="hero-metric-lbl">Total Spend</div>
            </div>
        </div>
    </div>
    <div class="hero-right">
        <span class="badge">Powered by IBM watsonx.ai</span>
        <span class="badge badge-blue">llama-3-3-70b-instruct</span>
        <span class="badge badge-teal">Docling PDF Parser</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Action buttons — inside glass strip, directly below hero
# ---------------------------------------------------------------------------
st.markdown('<div class="btn-strip">', unsafe_allow_html=True)
col_submit, col_analyze, col_summary, col_export, col_clear = st.columns(
    [1, 1, 1.5, 1.5, 1]
)

with col_submit:
    submit_clicked = st.button("🚀 Submit", type="primary", use_container_width=True)
    st.markdown('<div class="btn-sublabel">Parse & extract receipts</div>', unsafe_allow_html=True)

with col_analyze:
    analyze_clicked = st.button("📊 Analyze", use_container_width=True)
    st.markdown('<div class="btn-sublabel">Generate charts</div>', unsafe_allow_html=True)

with col_summary:
    summary_clicked = st.button("✨ Generate Summary", use_container_width=True)
    st.markdown('<div class="btn-sublabel">AI analyst summary</div>', unsafe_allow_html=True)

with col_export:
    if st.session_state.df is not None and not st.session_state.df.empty:
        csv_data = st.session_state.df.to_csv(index=False)
        st.download_button(
            label="⬇️ Export CSV",
            data=csv_data,
            file_name="expenses.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.button("⬇️ Export CSV", disabled=True, use_container_width=True)
    st.markdown('<div class="btn-sublabel">Download as spreadsheet</div>', unsafe_allow_html=True)

with col_clear:
    clear_clicked = st.button("🗑️ Clear All", use_container_width=True)
    st.markdown('<div class="btn-sublabel">Reset everything</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Upload zone
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">📂 Upload Receipts</div>', unsafe_allow_html=True)

uploaded_files = st.file_uploader(
    "Drop your PDF receipts here — or click to browse · max 10 files · PDF only",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files and len(uploaded_files) > 10:
    st.error("Maximum 10 files allowed. Only the first 10 will be processed.")
    uploaded_files = uploaded_files[:10]

# ---------------------------------------------------------------------------
# Clear All
# ---------------------------------------------------------------------------
if clear_clicked:
    st.session_state.df = None
    st.session_state.summary = None
    st.session_state.processed_hashes = set()
    clear_cache()
    st.rerun()

# ---------------------------------------------------------------------------
# Submit
# ---------------------------------------------------------------------------
if submit_clicked:
    if not uploaded_files:
        st.warning("Please upload at least one PDF file before submitting.")
    else:
        new_files = []
        for f in uploaded_files:
            h = _file_md5(f.getvalue())
            if h not in st.session_state.processed_hashes:
                new_files.append(f)

        if not new_files:
            st.warning("All uploaded files have already been processed.")
        else:
            total_files = len(new_files)

            # Styled progress container
            progress_container = st.empty()
            progress_container.markdown(
                f"""
                <div style="background:#FFFFFF;border:1px solid #D8D0F5;border-radius:14px;
                    padding:1.2rem 1.5rem;box-shadow:0 2px 14px rgba(124,92,216,0.09);
                    margin-bottom:0.75rem;">
                  <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.75rem;">
                    <div style="width:10px;height:10px;border-radius:50%;
                        background:#7C5CD8;animation:pulse 1.2s ease-in-out infinite;"></div>
                    <span style="font-size:0.85rem;font-weight:700;color:#1E0A4A;">
                        Processing {total_files} file{"s" if total_files != 1 else ""}…</span>
                  </div>
                  <div style="background:#EAE5FF;border-radius:999px;height:10px;
                      overflow:hidden;margin-bottom:0.55rem;">
                    <div style="width:5%;height:100%;border-radius:999px;
                        background:linear-gradient(90deg,#7C5CD8,#3B82D4);
                        transition:width 0.3s ease;"></div>
                  </div>
                  <div style="font-size:0.75rem;color:#5B4A9B;">
                      Starting — please wait…</div>
                </div>
                <style>
                  @keyframes pulse {{
                      0%,100% {{ opacity:1; transform:scale(1); }}
                      50% {{ opacity:0.5; transform:scale(1.3); }}
                  }}
                </style>
                """,
                unsafe_allow_html=True,
            )

            def progress_callback(completed, total, filename):
                pct = int((completed / total) * 100)
                progress_container.markdown(
                    f"""
                    <div style="background:#FFFFFF;border:1px solid #D8D0F5;border-radius:14px;
                        padding:1.2rem 1.5rem;box-shadow:0 2px 14px rgba(124,92,216,0.09);
                        margin-bottom:0.75rem;">
                      <div style="display:flex;align-items:center;justify-content:space-between;
                          margin-bottom:0.75rem;">
                        <div style="display:flex;align-items:center;gap:0.6rem;">
                          <div style="width:10px;height:10px;border-radius:50%;
                              background:#7C5CD8;animation:pulse 1.2s ease-in-out infinite;">
                          </div>
                          <span style="font-size:0.85rem;font-weight:700;color:#1E0A4A;">
                              Processing {total_files} file{"s" if total_files != 1 else ""}…
                          </span>
                        </div>
                        <span style="font-size:0.82rem;font-weight:700;color:#7C5CD8;">
                            {completed} / {total}</span>
                      </div>
                      <div style="background:#EAE5FF;border-radius:999px;height:10px;
                          overflow:hidden;margin-bottom:0.55rem;">
                        <div style="width:{pct}%;height:100%;border-radius:999px;
                            background:linear-gradient(90deg,#7C5CD8,#3B82D4);
                            transition:width 0.3s ease;"></div>
                      </div>
                      <div style="display:flex;align-items:center;justify-content:space-between;">
                        <div style="font-size:0.75rem;color:#5B4A9B;
                            overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:80%;">
                            📄 {filename}</div>
                        <div style="font-size:0.75rem;font-weight:700;color:#7C5CD8;">{pct}%</div>
                      </div>
                    </div>
                    <style>
                      @keyframes pulse {{
                          0%,100% {{ opacity:1; transform:scale(1); }}
                          50% {{ opacity:0.5; transform:scale(1.3); }}
                      }}
                    </style>
                    """,
                    unsafe_allow_html=True,
                )

            df_new, debug_info = process_invoices(
                new_files,
                max_workers=2,
                progress_callback=progress_callback,
            )

            progress_container.empty()

            if df_new is not None and not df_new.empty:
                if st.session_state.df is None:
                    st.session_state.df = df_new
                else:
                    st.session_state.df = pd.concat(
                        [st.session_state.df, df_new], ignore_index=True
                    )

            for f in new_files:
                fname = f.name if hasattr(f, "name") else str(f)
                debug_val = debug_info.get(fname, "")
                if not debug_val.startswith("ERROR"):
                    h = _file_md5(f.getvalue())
                    st.session_state.processed_hashes.add(h)

            st.session_state.summary = None

            failed = {
                fname: msg
                for fname, msg in debug_info.items()
                if msg.startswith("ERROR")
            }
            if failed:
                detail_lines = "\n".join(
                    f"- **{fname}**: {msg}" for fname, msg in failed.items()
                )
                st.warning("The following files could not be processed:\n\n" + detail_lines)

            success_count = len(new_files) - len(failed)
            if success_count > 0:
                st.success(f"Successfully processed {success_count} file(s).")

# ---------------------------------------------------------------------------
# Results section
# ---------------------------------------------------------------------------
if st.session_state.df is not None and not st.session_state.df.empty:
    df = st.session_state.df
    total_amt    = df["Amount"].sum() if "Amount" in df.columns else 0.0
    n_files      = len(st.session_state.processed_hashes)
    n_items      = len(df)
    avg_per_file = (total_amt / n_files) if n_files > 0 else 0.0

    st.markdown('<div class="section-title">📈 Overview</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="card"><div class="card-accent card-accent-purple"></div>'
            f'<div class="metric-icon-wrap icon-bg-purple">📁</div>'
            f'<div class="metric-label">Files Processed</div>'
            f'<div class="metric-value">{n_files}</div>'
            f'<div class="metric-trend">↑ receipts ingested</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="card"><div class="card-accent card-accent-blue"></div>'
            f'<div class="metric-icon-wrap icon-bg-blue">📋</div>'
            f'<div class="metric-label">Line Items</div>'
            f'<div class="metric-value">{n_items}</div>'
            f'<div class="metric-trend">↑ charges extracted</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="card"><div class="card-accent card-accent-teal"></div>'
            f'<div class="metric-icon-wrap icon-bg-teal">💵</div>'
            f'<div class="metric-label">Total Amount</div>'
            f'<div class="metric-value">${total_amt:,.2f}</div>'
            f'<div class="metric-trend">across all receipts</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="card"><div class="card-accent card-accent-violet"></div>'
            f'<div class="metric-icon-wrap icon-bg-violet">📊</div>'
            f'<div class="metric-label">Avg per File</div>'
            f'<div class="metric-value">${avg_per_file:,.2f}</div>'
            f'<div class="metric-trend">total ÷ files</div></div>',
            unsafe_allow_html=True,
        )

    # ── Budget Tracking ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">💰 Budget Tracking</div>', unsafe_allow_html=True)

    total_budget = st.session_state.budget_total
    total_spent  = df["Amount"].sum() if "Amount" in df.columns else 0.0
    budget_ratio = (total_spent / total_budget) if total_budget > 0 else 0.0
    pct          = min(budget_ratio * 100, 100)

    if budget_ratio > 1.0:
        fill_color = f"linear-gradient(90deg, {CLR_GREEN}, {CLR_AMBER}, {CLR_RED})"
    elif budget_ratio >= 0.8:
        fill_color = f"linear-gradient(90deg, {CLR_GREEN}, {CLR_AMBER})"
    else:
        fill_color = f"linear-gradient(90deg, {CLR_GREEN}, #34D399)"

    over_label = f" (⚠️ +${total_spent - total_budget:,.2f} over)" if total_spent > total_budget else ""
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;font-size:0.8rem;'
        f'font-weight:600;color:{TX_SECONDARY};margin-bottom:0.35rem;">'
        f'<span>Total Spent: <strong style="color:{TX_PRIMARY}">${total_spent:,.2f}</strong>{over_label}</span>'
        f'<span>Budget: <strong style="color:{TX_PRIMARY}">${total_budget:,.2f}</strong></span>'
        f'</div>'
        f'<div class="prog-wrap">'
        f'  <div class="prog-fill" style="width:{pct:.1f}%;background:{fill_color};">'
        f'    <span class="prog-label">{budget_ratio * 100:.1f}%</span>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if total_spent > total_budget:
        st.error(f"⚠️ Over budget by ${total_spent - total_budget:,.2f}")
    elif budget_ratio >= 0.8:
        st.warning("⚠️ Approaching budget limit")
    else:
        st.success("✅ Within budget")

    # ── Per-category donut rings ─────────────────────────────────────────
    st.markdown('<div class="section-title">🏷️ Category Budget Status</div>', unsafe_allow_html=True)

    cat_budgets_map = {
        "Office Supplies": st.session_state.budget_office_supplies,
        "Equipment":       st.session_state.budget_equipment,
        "Services":        st.session_state.budget_services,
        "Utilities":       st.session_state.budget_utilities,
    }
    cat_colors_map = {
        "Office Supplies": CLR_PURPLE,
        "Equipment":       CLR_BLUE,
        "Services":        CLR_GREEN,
        "Utilities":       CLR_AMBER,
    }

    donut_html = '<div style="display:grid;grid-template-columns:1fr 1fr;gap:0.5rem;">'
    for cat, cat_budget in cat_budgets_map.items():
        cat_spent = float(
            df[df["Doc Type"] == cat]["Amount"].sum()
            if "Amount" in df.columns else 0.0
        )
        cat_ratio       = (cat_spent / cat_budget) if cat_budget > 0 else 0.0
        cat_pct_clamped = min(cat_ratio, 1.0)
        r          = 16
        circ       = 2 * 3.14159 * r
        fill_dash  = circ * cat_pct_clamped
        empty_dash = circ - fill_dash
        dot_clr    = CLR_RED if cat_ratio > 1.0 else (CLR_AMBER if cat_ratio >= 0.8 else CLR_GREEN)
        ring_clr   = cat_colors_map.get(cat, CLR_PURPLE)
        status_txt = "OVER" if cat_ratio > 1.0 else ("HIGH" if cat_ratio >= 0.8 else "OK")

        donut_html += (
            f'<div style="background:#FFFFFF;border:1px solid #D8D0F5;border-radius:12px;'
            f'padding:0.8rem 1rem;display:flex;align-items:center;gap:0.8rem;'
            f'box-shadow:0 1px 6px rgba(124,92,216,0.07);">'
            f'<svg width="44" height="44" viewBox="0 0 44 44">'
            f'  <circle cx="22" cy="22" r="{r}" fill="none" stroke="rgba(0,0,0,0.07)" stroke-width="5"/>'
            f'  <circle cx="22" cy="22" r="{r}" fill="none" stroke="{ring_clr}" stroke-width="5"'
            f'    stroke-dasharray="{fill_dash:.2f} {empty_dash:.2f}"'
            f'    stroke-linecap="round" transform="rotate(-90 22 22)"/>'
            f'</svg>'
            f'<div style="flex:1;min-width:0;">'
            f'  <div style="font-size:0.82rem;font-weight:600;color:#1E0A4A;">{cat}</div>'
            f'  <div style="font-size:0.7rem;color:#5B4A9B;margin-top:0.1rem;">'
            f'    ${cat_spent:,.2f} / ${cat_budget:,.2f}</div>'
            f'  <div style="font-size:0.68rem;font-weight:700;color:{dot_clr};margin-top:0.15rem;">'
            f'    {cat_ratio * 100:.1f}% · {status_txt}</div>'
            f'</div>'
            f'</div>'
        )
    donut_html += '</div>'
    st.markdown(donut_html, unsafe_allow_html=True)

    # ── Expense table ────────────────────────────────────────────────────
    st.markdown('<div class="section-title">📋 Expense Line Items</div>', unsafe_allow_html=True)

    raw_cols = ["Date", "Vendor", "Doc Type", "Category", "Description", "Currency", "Amount"]
    display_map = {
        "Date":        "📅 Date",
        "Vendor":      "🏢 Vendor",
        "Doc Type":    "📄 Doc Type",
        "Category":    "🏷️ Category",
        "Description": "📝 Description",
        "Currency":    "💱 Currency",
        "Amount":      "💵 Amount",
    }
    display_df = df.copy()
    for col in raw_cols:
        if col not in display_df.columns:
            display_df[col] = ""
    display_df = display_df[raw_cols].rename(columns=display_map)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Analyze charts
# ---------------------------------------------------------------------------
if analyze_clicked:
    if st.session_state.df is None or st.session_state.df.empty:
        st.warning("Please upload and submit receipts first.")
    else:
        st.markdown(
            '<div class="analytics-header">'
            '  <div><h3>📊 Expense Analytics</h3>'
            '  <p>Visual breakdown of your government expense data</p></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        cat_budgets = {
            "Office Supplies": st.session_state.budget_office_supplies,
            "Equipment":       st.session_state.budget_equipment,
            "Services":        st.session_state.budget_services,
            "Utilities":       st.session_state.budget_utilities,
        }
        charts = analyze_invoices(
            st.session_state.df,
            category_budgets=cat_budgets,
            dark_mode=False,
        )
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.plotly_chart(charts[0], use_container_width=True)  # vendor
        with r1c2:
            st.plotly_chart(charts[1], use_container_width=True)  # category donut
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.plotly_chart(charts[2], use_container_width=True)  # doc type
        with r2c2:
            if len(charts) == 4:
                st.plotly_chart(charts[3], use_container_width=True)  # budget vs actual

# ---------------------------------------------------------------------------
# Generate Summary
# ---------------------------------------------------------------------------
if summary_clicked:
    if st.session_state.df is None or st.session_state.df.empty:
        st.warning("Please upload and submit receipts first.")
    else:
        with st.spinner("✨ Generating AI summary with IBM watsonx.ai..."):
            st.session_state.summary = generate_summary(st.session_state.df)

if st.session_state.summary:
    st.markdown('<div class="section-title">✨ AI Summary</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="summary-card">'
        f'  <div class="summary-card-header">✨ &nbsp;IBM watsonx.ai Analysis</div>'
        f'  <div class="summary-card-body">{st.session_state.summary}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
