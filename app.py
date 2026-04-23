import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io
import warnings
warnings.filterwarnings('ignore')

from ollamaclient import OllamaClient
from Data_processor import DataProcessor
from chart_generator import ChartGenerator
from Report_generator import ReportGenerator

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataMind AI Analyst",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg:      #0e0e10;
    --surface: #161618;
    --surface2:#1c1c1f;
    --border:  #2a2a2e;
    --border2: #333338;
    --text:    #e8e8ea;
    --muted:   #666670;
    --dim:     #3a3a40;
    --accent:  #4f7fff;
    --green:   #3ecf8e;
    --amber:   #d4a017;
    --red:     #e5534b;
    --mono:    'JetBrains Mono', monospace;
}

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'Inter', system-ui, sans-serif;
    font-size: 14px;
    background: var(--bg);
    color: var(--text);
    -webkit-font-smoothing: antialiased;
}
.stApp { background: var(--bg); }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span:not(.badge-success):not(.badge-warn):not(.badge-danger) {
    color: var(--text) !important;
}

/* ── Fix Streamlit widget text visibility ── */
.stRadio label p, .stCheckbox label p, .stSelectbox label,
.stTextInput label, .stSlider label {
    color: var(--text) !important;
}
/* Radio option text */
div[role="radiogroup"] label p {
    color: var(--text) !important;
}
/* Metric labels and values */
[data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
}
[data-testid="stMetricValue"] {
    color: var(--text) !important;
}
/* Info/warning boxes */
.stAlert p {
    color: inherit !important;
}

/* ── Brand ── */
.brand {
    font-family: var(--mono);
    font-size: 1.05rem;
    font-weight: 500;
    color: var(--text);
    letter-spacing: -.01em;
}
.brand span { color: var(--accent); }
.brand-sub {
    font-size: .68rem;
    color: var(--muted);
    letter-spacing: .06em;
    text-transform: uppercase;
    margin-top: .15rem;
}

/* ── Mode banners ── */
.mode-banner-simple, .mode-banner-tech {
    border-radius: 6px;
    padding: .75rem 1rem;
    margin-bottom: 1rem;
    font-size: .8rem;
    line-height: 1.6;
}
.mode-banner-simple {
    background: rgba(62,207,142,.06);
    border: 1px solid rgba(62,207,142,.2);
}
.mode-banner-tech {
    background: rgba(79,127,255,.06);
    border: 1px solid rgba(79,127,255,.2);
}
.mode-title {
    font-family: var(--mono);
    font-size: .75rem;
    font-weight: 500;
    margin-bottom: .35rem;
}
.mode-desc { color: var(--muted); }

/* ── KPI cards ── */
.kpi-card {
    flex: 1;
    min-width: 120px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: .9rem 1rem;
}
.kpi-icon  { font-size: 1rem; margin-bottom: .4rem; opacity: .7; }
.kpi-label {
    font-size: .65rem;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: var(--muted);
    margin-bottom: .2rem;
}
.kpi-value {
    font-family: var(--mono);
    font-size: 1.35rem;
    font-weight: 500;
    color: var(--text);
    line-height: 1.15;
}
.kpi-sub { font-size: .68rem; color: var(--muted); margin-top: .15rem; }

/* ── Type badges ── */
.type-badge {
    display: inline-flex;
    align-items: center;
    gap: .25rem;
    border-radius: 4px;
    padding: .15rem .5rem;
    font-size: .68rem;
    font-weight: 500;
    letter-spacing: .02em;
    margin: .12rem;
}
.type-numeric  { background: rgba(79,127,255,.1);  border: 1px solid rgba(79,127,255,.25); color: #7ba3ff; }
.type-category { background: rgba(62,207,142,.08); border: 1px solid rgba(62,207,142,.2);  color: #5dd4a0; }
.type-datetime { background: rgba(212,160,23,.08); border: 1px solid rgba(212,160,23,.22); color: #d4a017; }
.type-text     { background: rgba(160,160,170,.07);border: 1px solid rgba(160,160,170,.18);color: #888896; }
.type-boolean  { background: rgba(62,207,142,.08); border: 1px solid rgba(62,207,142,.2);  color: #5dd4a0; }

/* ── Section labels ── */
.section-header {
    font-family: var(--mono);
    font-size: .65rem;
    text-transform: uppercase;
    letter-spacing: .12em;
    color: var(--muted);
    margin: 1.4rem 0 .7rem 0;
    padding-bottom: .4rem;
    border-bottom: 1px solid var(--border);
}
.chart-section-label {
    display: flex;
    align-items: center;
    gap: .5rem;
    font-size: .65rem;
    text-transform: uppercase;
    letter-spacing: .12em;
    color: var(--muted);
    margin: 1.6rem 0 .6rem 0;
    padding-bottom: .4rem;
    border-bottom: 1px solid var(--border);
}
.chart-section-label .dot {
    width: 5px; height: 5px;
    border-radius: 50%;
    flex-shrink: 0;
}
.dot-numeric  { background: var(--accent); }
.dot-category { background: var(--green); }
.dot-datetime { background: var(--amber); }
.dot-cross    { background: var(--muted); }

/* ── Metric card (sidebar) ── */
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: .75rem .9rem;
    margin-bottom: .5rem;
}
.metric-label {
    font-size: .62rem;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: var(--muted);
    margin-bottom: .2rem;
}
.metric-value {
    font-family: var(--mono);
    font-size: 1.25rem;
    font-weight: 500;
    color: var(--text);
}

/* ── Chat bubbles ── */
.chat-user {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px 10px 2px 10px;
    padding: .8rem 1rem;
    margin: .5rem 0 .5rem 2.5rem;
    color: var(--text);
    font-size: .88rem;
}
.chat-ai {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px 10px 10px 2px;
    padding: .8rem 1rem;
    margin: .5rem 2.5rem .5rem 0;
    color: var(--text);
    line-height: 1.75;
    font-size: .88rem;
}
.chat-label {
    font-family: var(--mono);
    font-size: .6rem;
    text-transform: uppercase;
    letter-spacing: .1em;
    color: var(--muted);
    margin-bottom: .4rem;
}

/* ── Insight / info boxes ── */
.insight-box {
    border-left: 2px solid var(--border2);
    padding: .7rem .9rem;
    margin: .4rem 0;
    line-height: 1.75;
    font-size: .88rem;
}
.good-box {
    background: rgba(62,207,142,.05);
    border: 1px solid rgba(62,207,142,.15);
    border-radius: 6px;
    padding: .7rem .9rem;
    margin: .4rem 0;
    font-size: .88rem;
}
.warn-box {
    background: rgba(212,160,23,.05);
    border: 1px solid rgba(212,160,23,.18);
    border-radius: 6px;
    padding: .7rem .9rem;
    margin: .4rem 0;
    font-size: .88rem;
}
.stat-pill {
    display: inline-block;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: .15rem .5rem;
    font-family: var(--mono);
    font-size: .72rem;
    color: var(--text);
    margin: .15rem;
}

/* ── Badge colours ── */
.badge-success { color: var(--green);  font-weight: 500; }
.badge-warn    { color: var(--amber);  font-weight: 500; }
.badge-danger  { color: var(--red);    font-weight: 500; }

/* ── Buttons ── */
.stButton > button {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 6px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: .82rem !important;
    font-weight: 500 !important;
    padding: .4rem 1rem !important;
    transition: background .15s, border-color .15s !important;
}
.stButton > button:hover {
    background: var(--surface) !important;
    border-color: var(--dim) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
    padding: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #a0a0b0 !important;
    border-radius: 0 !important;
    font-size: .85rem !important;
    font-weight: 500 !important;
    padding: .6rem 1.1rem !important;
    border-bottom: 2px solid transparent !important;
    white-space: nowrap !important;
}
.stTabs [data-baseweb="tab"] p {
    color: #a0a0b0 !important;
    font-size: .85rem !important;
    margin: 0 !important;
}
.stTabs [aria-selected="true"] {
    background: transparent !important;
    color: var(--text) !important;
    border-bottom: 2px solid var(--accent) !important;
}
.stTabs [aria-selected="true"] p {
    color: var(--text) !important;
}
/* Fix Streamlit overriding tab text colour */
button[data-baseweb="tab"] > div > p {
    color: inherit !important;
}

/* ── Pin / dashboard cards ── */
.pin-card-header {
    display: flex;
    align-items: center;
    padding: .5rem .9rem;
    border-bottom: 1px solid var(--border);
}
.pin-card-title {
    font-family: var(--mono);
    font-size: .72rem;
    color: var(--muted);
}
.pin-card-note {
    font-size: .75rem;
    color: var(--muted);
    padding: .35rem .9rem .5rem;
}
.pin-empty {
    text-align: center;
    padding: 4rem 2rem;
    color: var(--muted);
}

/* ── Misc ── */
[data-testid="stDataFrame"] { border-radius: 6px; overflow: hidden; }
[data-testid="stFileUploader"] { border-radius: 6px !important; }
/* File uploader text */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploaderDropzoneInstructions"] p {
    color: var(--text) !important;
}
::-webkit-scrollbar { width: 3px; height: 3px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }
#MainMenu, footer, header { visibility: hidden; }
/* Ensure caption text is readable */
.stCaption p { color: var(--muted) !important; }
/* Spinner text */
.stSpinner p { color: var(--text) !important; }
/* Download button text */
.stDownloadButton button { color: var(--text) !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    "df": None, "filename": None, "chat_history": [],
    "analysis_done": False, "summary": None, "user_mode": "simple",
    "saved_charts": [],
    "last_built_fig": None,
    "last_built_title": "",
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

ollama    = OllamaClient()
proc      = DataProcessor()
chart_gen = ChartGenerator()
reporter  = ReportGenerator()

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="brand">data<span>mind</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">AI Analyst · Ollama + Mistral</div>', unsafe_allow_html=True)
    st.markdown("---")

    ok = ollama.check_connection()
    st.markdown("🟢 **Ollama** — Connected" if ok else "🔴 **Ollama** — Not running")
    if not ok:
        st.caption("`ollama serve`  →  `ollama pull mistral`")

    st.markdown('<div class="section-header">Upload Data</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("CSV / Excel / JSON", type=["csv","xlsx","xls","json"],
                                label_visibility="collapsed")
    if uploaded and st.session_state.filename != uploaded.name:
        with st.spinner("Loading…"):
            df_new, err = proc.load_file(uploaded)
        if err:
            st.error(err)
        else:
            st.session_state.df            = df_new
            st.session_state.filename      = uploaded.name
            st.session_state.analysis_done = False
            st.session_state.chat_history  = []
            st.session_state.summary       = None
            st.success(f"✅ {len(df_new):,} rows × {len(df_new.columns)} cols")

    st.markdown('<div class="section-header">👤 Who Are You?</div>', unsafe_allow_html=True)
    mode_choice = st.radio(
        "mode",
        ["🟢 Non-Tech User", "🔬 Tech / Data Analyst"],
        label_visibility="collapsed",
        key="mode_radio"
    )
    st.session_state.user_mode = "simple" if "Non-Tech" in mode_choice else "tech"
    mode = st.session_state.user_mode

    if mode == "simple":
        st.markdown("""
        <div class="mode-banner-simple">
            <div class="mode-title" style="color:#10b981;">🟢 Non-Tech Mode — What you get:</div>
            <div class="mode-desc">
            • Plain English summaries (no jargon)<br>
            • Simple chart labels & explanations<br>
            • Story-style AI insights<br>
            • "What this means" callouts<br>
            • Guided suggestions only<br>
            • Hidden raw statistics tables
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="mode-banner-tech">
            <div class="mode-title" style="color:#a78bfa;">🔬 Tech Mode — What you get:</div>
            <div class="mode-desc">
            • Full descriptive statistics (mean, std, quartiles)<br>
            • Skewness & kurtosis analysis<br>
            • Outlier detection (IQR + Z-score)<br>
            • Correlation matrix with p-values<br>
            • Distribution normality checks<br>
            • Raw data type diagnostics<br>
            • Feature importance heatmap
            </div>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.df is not None:
        df = st.session_state.df
        st.markdown('<div class="section-header">Quick Stats</div>', unsafe_allow_html=True)
        miss  = df.isnull().sum().sum()
        pct   = miss / (len(df) * len(df.columns)) * 100
        badge = "badge-success" if pct < 5 else "badge-warn" if pct < 20 else "badge-danger"
        for label, val in [("Rows", f"{len(df):,}"), ("Columns", str(len(df.columns))),
                           ("Missing", f'<span class="{badge}">{pct:.1f}%</span>'),
                           ("Duplicates", str(df.duplicated().sum()))]:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{val}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.caption("No API key · 100% local · Your data stays private")

# ═══════════════════════════════════════════════════════════════════════════════
# LANDING
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.df is None:
    st.markdown("""
    <div style="padding:5rem 2rem 3rem; max-width:560px; margin:0 auto;">
        <div style="font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:500;
                    color:#e8e8ea; letter-spacing:-.02em; margin-bottom:.5rem;">
            data<span style="color:#4f7fff;">mind</span>
        </div>
        <div style="color:#666670; font-size:.95rem; line-height:1.7; margin-bottom:3rem;">
            Local AI data analyst. No API key. No cloud.<br>
            Upload a file to get started.
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    feats = [
        ("Overview",  "Column profiling, distributions, missing value summary"),
        ("Visualize", "18 chart types — auto-routed by data type"),
        ("AI Chat",   "Ask questions in plain English, Mistral answers"),
        ("Outliers",  "IQR and Z-score outlier detection per column"),
        ("Clean",     "Fix types, nulls, duplicates — download result"),
        ("Dashboard", "Pin charts, reorder, export as standalone HTML"),
    ]
    for col, (title, desc) in zip([c1,c2,c3,c1,c2,c3], feats):
        with col:
            st.markdown(f"""
            <div class="metric-card" style="padding:1rem;">
                <div style="font-family:'JetBrains Mono',monospace;font-size:.78rem;
                            color:#e8e8ea;margin-bottom:.35rem;">{title}</div>
                <div style="font-size:.78rem;color:#666670;line-height:1.55;">{desc}</div>
            </div>""", unsafe_allow_html=True)
    st.stop()

# ── Data ready ────────────────────────────────────────────────────────────────
df   = st.session_state.df
mode = st.session_state.user_mode

n_saved    = len(st.session_state.saved_charts)
dash_badge = f" ({n_saved})" if n_saved else ""
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Overview", "📈 Visualize", "🔍 Outliers & Stats",
    "🧹 Clean Data", "🤖 AI Chat", f"📌 My Dashboard{dash_badge}", "📋 Report"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include=["object","category"]).columns.tolist()

    if mode == "simple":
        st.markdown("""
        <div class="good-box">
            👋 <strong>Welcome!</strong> You're in <em>Non-Tech mode</em>. 
            Everything is explained in plain English — no data science jargon.
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header">📖 What Does Your Data Look Like?</div>', unsafe_allow_html=True)
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("📄 Total Records", f"{len(df):,}",    help="Each row is one record/entry")
        r2.metric("📋 Data Fields",   str(len(df.columns)), help="Each column is one type of information")
        r3.metric("🔢 Number Fields", str(len(num_cols)), help="Fields that contain numbers")
        r4.metric("🔤 Text Fields",   str(len(cat_cols)), help="Fields that contain words/categories")

        st.markdown('<div class="section-header">👀 A Peek at Your Data (first 10 rows)</div>', unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True, height=250)

        st.markdown('<div class="section-header">📚 What Each Column Contains</div>', unsafe_allow_html=True)
        for col in df.columns[:15]:
            dtype = df[col].dtype
            miss  = df[col].isnull().sum()
            if dtype in [np.float64, np.int64, np.float32, np.int32]:
                kind   = "🔢 Numbers"
                detail = f"Ranges from **{df[col].min():.2g}** to **{df[col].max():.2g}**, average is **{df[col].mean():.2g}**"
            elif "datetime" in str(dtype):
                kind   = "📅 Dates"
                detail = f"From **{df[col].min()}** to **{df[col].max()}**"
            else:
                kind = "🔤 Text / Category"
                top3 = df[col].value_counts().head(3).index.tolist()
                detail = f"Most common: **{', '.join(str(x) for x in top3)}**"
            miss_note = f" ⚠️ {miss} missing entries." if miss > 0 else " ✅ No missing entries."
            st.markdown(f"""
            <div class="insight-box">
                <strong>{col}</strong> &nbsp;·&nbsp; {kind}<br>
                <span style="color:var(--muted);font-size:.85rem;">{detail}.{miss_note}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header">🧠 What the AI Sees in Your Data</div>', unsafe_allow_html=True)
        if not st.session_state.analysis_done:
            st.info("Click below and the AI will explain your data in simple terms.")
            if st.button("✨ Explain My Data (Simple)"):
                with st.spinner("Reading your data…"):
                    prompt = proc.build_summary_prompt(df, "simple")
                    st.session_state.summary = ollama.chat(prompt)
                    st.session_state.analysis_done = True
                    st.rerun()
        else:
            st.markdown(f'<div class="chat-ai">{st.session_state.summary}</div>', unsafe_allow_html=True)
            if st.button("🔄 Refresh Explanation"):
                st.session_state.analysis_done = False; st.rerun()

    else:
        st.markdown("""
        <div class="mode-banner-tech">
            🔬 <strong>Tech Mode</strong> — Full statistical diagnostics, skewness, 
            kurtosis, correlation strengths and data quality flags are shown below.
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header">Dataset Schema & Diagnostics</div>', unsafe_allow_html=True)
        col_info = proc.get_column_info_tech(df)
        st.dataframe(col_info, use_container_width=True)

        st.markdown('<div class="section-header">Descriptive Statistics (Full)</div>', unsafe_allow_html=True)
        st.dataframe(df.describe(include="all").T.round(4), use_container_width=True)

        if num_cols:
            st.markdown('<div class="section-header">Skewness & Kurtosis</div>', unsafe_allow_html=True)
            sk_df = pd.DataFrame({
                "Column": num_cols,
                "Skewness": [df[c].skew() for c in num_cols],
                "Kurtosis": [df[c].kurtosis() for c in num_cols],
                "Skew Interpretation": [
                    "Symmetric" if abs(df[c].skew()) < 0.5
                    else ("Moderate right skew" if df[c].skew() > 0 else "Moderate left skew")
                    if abs(df[c].skew()) < 1 else
                    ("High right skew" if df[c].skew() > 0 else "High left skew")
                    for c in num_cols
                ],
            }).round(4)
            st.dataframe(sk_df, use_container_width=True)

            if len(num_cols) >= 2:
                st.markdown('<div class="section-header">Correlation Matrix</div>', unsafe_allow_html=True)
                corr = df[num_cols].corr().round(3)
                fig_corr = go.Figure(go.Heatmap(
                    z=corr.values, x=corr.columns, y=corr.index,  # Fix 1: y=corr.columns → y=corr.index
                    colorscale="RdBu", zmin=-1, zmax=1,
                    text=corr.values.round(2), texttemplate="%{text}",
                ))
                fig_corr.update_layout(
                    template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)", height=400,
                    margin=dict(l=10, r=10, t=30, b=10),
                    title="Pearson Correlation Heatmap"
                )
                st.plotly_chart(fig_corr, use_container_width=True)

                st.markdown('<div class="section-header">Strong Correlations (|r| > 0.5)</div>', unsafe_allow_html=True)
                pairs = []
                for i in range(len(corr.columns)):
                    for j in range(i + 1, len(corr.columns)):
                        r = corr.iloc[i, j]
                        if abs(r) > 0.5:
                            strength  = "Very Strong" if abs(r) > 0.8 else "Strong" if abs(r) > 0.65 else "Moderate"
                            direction = "Positive" if r > 0 else "Negative"
                            pairs.append({
                                "Variable A": corr.index[i],    # Fix 2: corr.columns[i] → corr.index[i]
                                "Variable B": corr.columns[j],
                                "r": round(r, 3),
                                "Strength": strength,
                                "Direction": direction,
                            })
                if pairs:
                    st.dataframe(pd.DataFrame(pairs), use_container_width=True)
                else:
                    st.info("No strong correlations found (all |r| < 0.5)")

        st.markdown('<div class="section-header">🧠 AI Technical Analysis</div>', unsafe_allow_html=True)
        if not st.session_state.analysis_done:
            if st.button("🔬 Run Technical AI Analysis"):
                with st.spinner("Running full statistical analysis…"):
                    prompt = proc.build_summary_prompt(df, "tech")
                    st.session_state.summary = ollama.chat(prompt)
                    st.session_state.analysis_done = True
                    st.rerun()
        else:
            st.markdown(f'<div class="chat-ai">{st.session_state.summary}</div>', unsafe_allow_html=True)
            if st.button("🔄 Regenerate Analysis"):
                st.session_state.analysis_done = False; st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — VISUALIZE
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    num_cols  = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols  = [c for c in df.select_dtypes(include=["object","category"]).columns
                 if df[c].nunique() <= 40]
    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    bool_cols = df.select_dtypes(include="bool").columns.tolist()

    cards     = chart_gen.kpi_cards(df)
    cols_kpi  = st.columns(len(cards))
    for col, card in zip(cols_kpi, cards):
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-icon">{card['icon']}</div>
                <div class="kpi-label">{card['label']}</div>
                <div class="kpi-value">{card['value']}</div>
                <div class="kpi-sub">{card['sub']}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("**Column types in your dataset:**")
    badges_html = ""
    for c in df.columns:
        dtype = df[c].dtype
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            cls, icon = "type-datetime", "📅"
        elif pd.api.types.is_numeric_dtype(dtype):
            cls, icon = "type-numeric", "🔢"
        elif dtype == bool:
            cls, icon = "type-boolean", "✅"
        elif df[c].nunique() <= 40:
            cls, icon = "type-category", "🔤"
        else:
            cls, icon = "type-text", "📝"
        badges_html += f'<span class="type-badge {cls}">{icon} {c}</span>'
    st.markdown(f'<div style="margin-bottom:1rem;">{badges_html}</div>', unsafe_allow_html=True)
    st.markdown("---")

    dash_tab, build_tab = st.tabs(["📊 Auto Dashboard", "🔧 Custom Chart Builder"])

    # Fix 3: use unique key derived from chart title hash when key_suffix is empty
    # to prevent DuplicateWidgetID errors when multiple charts share the same default suffix
    def _chart_card(fig, key_suffix=""):
        st.plotly_chart(fig, use_container_width=True)
        title    = fig.layout.title.text if fig.layout.title and fig.layout.title.text else "Chart"
        safe_key = key_suffix if key_suffix else str(abs(hash(title)))
        if st.button("📌 Save to Dashboard", key=f"save_auto_{safe_key}",
                     use_container_width=True):
            st.session_state.saved_charts.append({"title": title, "fig": fig, "note": ""})
            st.success(f"✅ Saved! ({len(st.session_state.saved_charts)} on dashboard)")

    with dash_tab:
        if date_cols:
            st.markdown("""<div class="chart-section-label">
                <span class="dot dot-datetime"></span> DATE / TIME ANALYSIS
            </div>""", unsafe_allow_html=True)
            dc = date_cols[0]
            if num_cols:
                ts_fig = chart_gen.time_series(df, dc, num_cols[0])
                _chart_card(ts_fig, "ts")
                if df[dc].dt.year.nunique() > 1:
                    _chart_card(chart_gen.yoy_bar(df, dc, num_cols[0]), "yoy")

        if num_cols:
            st.markdown("""<div class="chart-section-label">
                <span class="dot dot-numeric"></span> NUMERIC ANALYSIS
            </div>""", unsafe_allow_html=True)
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                _chart_card(chart_gen.histogram(df, num_cols[0]), "hist0")
            with r1c2:
                if len(num_cols) >= 2:
                    _chart_card(chart_gen.histogram(df, num_cols[1]), "hist1")
                elif cat_cols:
                    _chart_card(chart_gen.box(df, cat_cols[0], num_cols[0]), "box0")

            if len(num_cols) >= 2:
                r2c1, r2c2 = st.columns(2)
                with r2c1:
                    _chart_card(chart_gen.scatter(df, num_cols[0], num_cols[1],
                                                  color=cat_cols[0] if cat_cols else None), "scat0")
                with r2c2:
                    hm = chart_gen.heatmap(df)
                    if hm:
                        _chart_card(hm, "hm0")

        if cat_cols:
            st.markdown("""<div class="chart-section-label">
                <span class="dot dot-category"></span> CATEGORICAL ANALYSIS
            </div>""", unsafe_allow_html=True)
            rc1, rc2 = st.columns(2)
            with rc1:
                _chart_card(chart_gen.bar(df, cat_cols[0],
                                          num_cols[0] if num_cols else None,
                                          orientation="h"), "bar0")
            with rc2:
                if len(cat_cols) >= 2:
                    _chart_card(chart_gen.pie(df, cat_cols[1]), "pie1")
                else:
                    _chart_card(chart_gen.pie(df, cat_cols[0]), "pie0")

            if len(cat_cols) >= 1 and num_cols:
                rlo1, rlo2 = st.columns(2)
                with rlo1:
                    _chart_card(chart_gen.lollipop(df, cat_cols[0], num_cols[0]), "lollipop0")
                with rlo2:
                    if len(cat_cols) >= 2:
                        _chart_card(chart_gen.stacked_bar(df, cat_cols[0],
                                                          cat_cols[1],
                                                          num_cols[0] if num_cols else None), "stack0")
                    elif num_cols:
                        _chart_card(chart_gen.box(df, cat_cols[0], num_cols[0]), "box1")

        if not (num_cols or cat_cols or date_cols):
            st.info("Upload a dataset to see the auto dashboard.")

    with build_tab:
        b1, b2 = st.columns([1, 3])
        with b1:
            if mode == "simple":
                chart_options = {
                    "🤖 AI — Pick best chart": "Auto",
                    "📊 Distribution (Histogram)": "Histogram",
                    "🔵 Comparison (Scatter)": "Scatter",
                    "🏆 Top Categories (Bar)": "Bar",
                    "📅 Over Time (Line)": "Line",
                    "🍕 Share (Donut Pie)": "Pie",
                    "🌳 Proportion (Treemap)": "Treemap",
                    "📦 Spread (Box Plot)": "Box",
                    "🏅 Ranking (Lollipop)": "Lollipop",
                }
            else:
                chart_options = {
                    "🤖 Auto (AI picks)": "Auto",
                    "Histogram": "Histogram",
                    "Scatter + Trendline": "Scatter",
                    "Bar (vertical / horizontal)": "Bar",
                    "Line": "Line",
                    "Donut / Pie": "Pie",
                    "Treemap": "Treemap",
                    "Box Plot (notched)": "Box",
                    "Violin + Box": "Violin",
                    "Lollipop Ranking": "Lollipop",
                    "Stacked Bar": "StackedBar",
                    "Grouped Bar": "GroupedBar",
                    "Waterfall": "Waterfall",
                    "Funnel": "Funnel",
                    "Correlation Heatmap": "Heatmap",
                    "Time Series (with MA)": "TimeSeries",
                    "Year-over-Year Bar": "YoY",
                    "Scatter Matrix": "PairPlot",
                }
            selected_label = st.selectbox("Chart Type", list(chart_options.keys()))
            ct = chart_options[selected_label]

            needs_x   = ct not in ["Auto", "Heatmap", "PairPlot"]
            needs_y   = ct in ["Scatter","Line","Box","Violin","Lollipop","StackedBar",
                                "GroupedBar","Waterfall","Funnel","TimeSeries","YoY"]
            needs_cat = ct in ["StackedBar", "GroupedBar"]

            x_col = y_col = color_col = cat2_col = "(none)"
            log_x = log_y = False

            if needs_x:
                x_col = st.selectbox("X / Primary Column", df.columns.tolist())
            if needs_y:
                y_col = st.selectbox("Y / Value Column", ["(none)"] + df.columns.tolist())
            if ct in ["Scatter","Bar","Histogram"]:
                color_col = st.selectbox("Color By (optional)", ["(none)"] + cat_cols)
            if needs_cat:
                cat2_col = st.selectbox("Second Category (stack/group)", ["(none)"] + cat_cols)
            if mode == "tech" and ct in ["Scatter","Histogram"]:
                log_x = st.checkbox("Log scale X")
                log_y = st.checkbox("Log scale Y")
            if ct == "Bar":
                bar_orient = st.radio("Orientation", ["Horizontal ←","Vertical ↑"], horizontal=True)
                bar_orient = "h" if "Horiz" in bar_orient else "v"
            else:
                bar_orient = "v"

            gen_btn = st.button("📈 Generate Chart", use_container_width=True)

        with b2:
            if gen_btn:
                with st.spinner("Building chart…"):
                    x  = x_col     if x_col     != "(none)" else (num_cols[0] if num_cols else df.columns[0])
                    y  = y_col     if y_col     != "(none)" else None
                    cc = color_col if color_col != "(none)" else None
                    c2 = cat2_col  if cat2_col  != "(none)" else None
                    fig = None

                    try:
                        if   ct == "Auto":        fig = chart_gen.auto_chart(df, ollama)
                        elif ct == "Histogram":   fig = chart_gen.histogram(df, x, cc, log_x, log_y)
                        elif ct == "Scatter":
                            y2 = y or (num_cols[1] if len(num_cols) > 1 else x)
                            fig = chart_gen.scatter(df, x, y2, cc, log_x=log_x, log_y=log_y)
                        elif ct == "Bar":         fig = chart_gen.bar(df, x, y, bar_orient)
                        elif ct == "Line":
                            y2 = y or (num_cols[0] if num_cols else x)
                            fig = chart_gen.line(df, x, y2)
                        elif ct == "Pie":         fig = chart_gen.pie(df, x)
                        elif ct == "Treemap":     fig = chart_gen.treemap(df, x, y)
                        elif ct == "Box":         fig = chart_gen.box(df, x, y, cc)
                        elif ct == "Violin":      fig = chart_gen.violin(df, x, y, cc)
                        elif ct == "Lollipop":    fig = chart_gen.lollipop(df, x, y or "")
                        elif ct == "StackedBar":
                            c2b = c2 or (cat_cols[1] if len(cat_cols) > 1 else cat_cols[0])
                            fig = chart_gen.stacked_bar(df, x, c2b, y)
                        elif ct == "GroupedBar":
                            c2b = c2 or (cat_cols[1] if len(cat_cols) > 1 else cat_cols[0])
                            fig = chart_gen.grouped_bar(df, x, c2b, y)
                        elif ct == "Waterfall":
                            y2 = y or (num_cols[0] if num_cols else None)
                            if y2: fig = chart_gen.waterfall(df, x, y2)
                        elif ct == "Funnel":
                            y2 = y or (num_cols[0] if num_cols else None)
                            if y2: fig = chart_gen.funnel(df, x, y2)
                        elif ct == "Heatmap":     fig = chart_gen.heatmap(df)
                        elif ct == "TimeSeries":
                            y2 = y or (num_cols[0] if num_cols else None)
                            if y2: fig = chart_gen.time_series(df, x, y2)
                        elif ct == "YoY":
                            y2 = y or (num_cols[0] if num_cols else None)
                            if y2: fig = chart_gen.yoy_bar(df, x, y2)
                        elif ct == "PairPlot":    fig = chart_gen.pair_plot(df)
                    except Exception as e:
                        st.error(f"Chart error: {e}")

                    if fig:
                        st.session_state.last_built_fig   = fig
                        st.session_state.last_built_title = selected_label
                        st.plotly_chart(fig, use_container_width=True)

                        sa, sb = st.columns([3, 1])
                        with sa:
                            chart_note = st.text_input(
                                "Add a note (optional)",
                                placeholder="e.g. 'Sales peaked in Q3'",
                                key=f"note_{ct}_{x}",
                                label_visibility="collapsed",
                            )
                        with sb:
                            if st.button("📌 Save to Dashboard", use_container_width=True,
                                         key=f"save_{ct}_{x}"):
                                st.session_state.saved_charts.append({
                                    "title": f"{selected_label}  ·  {x}",
                                    "fig":   fig,
                                    "note":  chart_note,
                                })
                                st.success(f"✅ Chart saved! ({len(st.session_state.saved_charts)} on dashboard)")

                        if mode == "simple":
                            with st.spinner("Explaining…"):
                                expl = ollama.chat(
                                    f"In 2 simple sentences, explain what a '{selected_label}' chart "
                                    f"of column '{x}' tells us. Start with 'This chart shows…'"
                                )
                            st.markdown(f'<div class="good-box">💬 {expl}</div>',
                                        unsafe_allow_html=True)
                    else:
                        st.warning("Couldn't build this chart — check your column selections.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — OUTLIERS & STATS
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    num_cols = df.select_dtypes(include=np.number).columns.tolist()

    if mode == "simple":
        st.markdown("""
        <div class="good-box">
            🔍 <strong>Unusual Values Detector</strong> — This section finds rows in your data 
            that look "weird" or different from the rest. These might be data entry mistakes, 
            special cases, or just unusual events worth knowing about.
        </div>""", unsafe_allow_html=True)

        if not num_cols:
            st.info("No numeric columns found to check for unusual values.")
        else:
            sel_col = st.selectbox("Which column to check?", num_cols)
            if st.button("🔍 Find Unusual Values"):
                Q1, Q3  = df[sel_col].quantile(0.25), df[sel_col].quantile(0.75)
                IQR     = Q3 - Q1
                outliers = df[(df[sel_col] < Q1 - 1.5*IQR) | (df[sel_col] > Q3 + 1.5*IQR)]

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Rows",   f"{len(df):,}")
                c2.metric("Unusual Rows", f"{len(outliers):,}")
                c3.metric("% Unusual",    f"{len(outliers)/len(df)*100:.1f}%")

                if len(outliers) > 0:
                    st.markdown(f"""
                    <div class="warn-box">
                        ⚠️ Found <strong>{len(outliers)} unusual rows</strong> in <em>{sel_col}</em>. 
                        Normal values are between <strong>{Q1-1.5*IQR:.2g}</strong> and <strong>{Q3+1.5*IQR:.2g}</strong>.
                        Anything outside this range is flagged.
                    </div>""", unsafe_allow_html=True)
                    st.dataframe(outliers.head(20), use_container_width=True)
                else:
                    st.markdown('<div class="good-box">✅ No unusual values found — this column looks clean!</div>', unsafe_allow_html=True)

                fig = px.box(df, y=sel_col,
                             title=f"Spread of {sel_col} (dots outside box = unusual values)",
                             template="plotly_dark", color_discrete_sequence=["#7c3aed"])
                fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

                with st.spinner("AI is explaining this…"):
                    explanation = ollama.chat(
                        f"A column called '{sel_col}' has {len(outliers)} outliers out of {len(df)} rows "
                        f"(IQR method). Values outside {Q1-1.5*IQR:.2g} to {Q3+1.5*IQR:.2g} are flagged. "
                        f"In 2-3 simple sentences, explain what this means and whether the user should worry. "
                        f"Write as if speaking to someone non-technical."
                    )
                st.markdown(f'<div class="chat-ai"><div class="chat-label">🧠 AI Explanation</div>{explanation}</div>', unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="mode-banner-tech">
            🔬 <strong>Statistical Outlier Analysis</strong> — IQR method, Z-score method, 
            per-column distribution diagnostics and normality indicators.
        </div>""", unsafe_allow_html=True)

        if not num_cols:
            st.info("No numeric columns found.")
        else:
            sel_col = st.selectbox("Select column", num_cols)
            method  = st.radio("Outlier method", ["IQR (Tukey)", "Z-Score (|z|>3)"], horizontal=True)

            if st.button("🔬 Run Outlier Analysis"):
                col_data = df[sel_col].dropna()
                if method == "IQR (Tukey)":
                    Q1, Q3 = col_data.quantile(0.25), col_data.quantile(0.75)
                    IQR    = Q3 - Q1
                    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
                    mask = (df[sel_col] < lower) | (df[sel_col] > upper)
                else:
                    z = (df[sel_col] - df[sel_col].mean()) / df[sel_col].std()
                    mask = z.abs() > 3
                    lower = df[sel_col].mean() - 3*df[sel_col].std()
                    upper = df[sel_col].mean() + 3*df[sel_col].std()

                outliers = df[mask]
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Count",      f"{len(col_data):,}")
                m2.metric("Outliers",   f"{len(outliers):,}")
                m3.metric("% Outliers", f"{len(outliers)/len(col_data)*100:.2f}%")
                m4.metric("Skewness",   f"{col_data.skew():.3f}")
                m5.metric("Kurtosis",   f"{col_data.kurtosis():.3f}")

                st.markdown('<div class="section-header">Distribution Stats</div>', unsafe_allow_html=True)
                stat_cols  = st.columns(4)
                stats_dict = {
                    "Mean": col_data.mean(), "Median": col_data.median(),
                    "Std Dev": col_data.std(), "Variance": col_data.var(),
                    "Min": col_data.min(), "Max": col_data.max(),
                    "Q1 (25%)": col_data.quantile(.25), "Q3 (75%)": col_data.quantile(.75),
                }
                for i, (k, v) in enumerate(stats_dict.items()):
                    stat_cols[i % 4].metric(k, f"{v:.4g}")

                fig = px.histogram(df, x=sel_col, nbins=50,
                                   title=f"Distribution of {sel_col}",
                                   template="plotly_dark",
                                   color_discrete_sequence=["#7c3aed"])
                fig.add_vline(x=lower, line_dash="dash", line_color="#ef4444",
                              annotation_text=f"Lower bound ({lower:.2g})")
                fig.add_vline(x=upper, line_dash="dash", line_color="#ef4444",
                              annotation_text=f"Upper bound ({upper:.2g})")
                fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

                if len(outliers) > 0:
                    st.markdown('<div class="section-header">Outlier Rows</div>', unsafe_allow_html=True)
                    st.dataframe(outliers.head(50), use_container_width=True)

            st.markdown('<div class="section-header">All Numeric Columns — Extended Stats</div>', unsafe_allow_html=True)
            ext = []
            for c in num_cols:
                s = df[c].dropna()
                Q1, Q3 = s.quantile(.25), s.quantile(.75)
                IQR    = Q3 - Q1
                n_out  = ((s < Q1 - 1.5*IQR) | (s > Q3 + 1.5*IQR)).sum()
                ext.append({
                    "Column": c, "Count": len(s), "Mean": round(s.mean(), 3),
                    "Std": round(s.std(), 3), "Skew": round(s.skew(), 3),
                    "Kurt": round(s.kurtosis(), 3),
                    "Outliers(IQR)": n_out,
                    "% Outliers": round(n_out / len(s) * 100, 2),
                    "Shapiro-like": "Normal✅" if abs(s.skew()) < 0.5 else "Non-normal⚠️",
                })
            st.dataframe(pd.DataFrame(ext), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — CLEAN DATA
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    if mode == "simple":
        st.markdown("""
        <div class="good-box">
            🧹 <strong>Data Fixer</strong> — Click the buttons below to automatically fix common 
            problems in your data. Don't worry — we'll tell you exactly what was changed!
        </div>""", unsafe_allow_html=True)
        st.markdown('<div class="section-header">🚦 Data Health Check</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="mode-banner-tech">🧹 <strong>Data Cleaning Pipeline</strong> — Configure and apply transformations.</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-header">Quality Report</div>', unsafe_allow_html=True)

    quality = proc.quality_report(df)
    st.dataframe(quality, use_container_width=True)

    st.markdown('<div class="section-header">Cleaning Options</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if mode == "simple":
            drop_dup  = st.checkbox("Remove identical rows (duplicates)", value=True,
                                    help="If the same record appears twice, keep only one copy")
            fix_types = st.checkbox("Auto-fix number columns stored as text", value=True,
                                    help="If a column has numbers but is stored as text, fix it")
            handle_missing = st.selectbox("What to do with empty cells?", [
                "Leave them alone",
                "Delete rows with any empty cells",
                "Fill numbers with the middle value (median)",
                "Fill numbers with the average (mean)",
                "Fill text with the most common value",
                "Fill everything with 'Unknown' or 0",
            ])
            missing_map = {
                "Leave them alone":                              "Keep as-is",
                "Delete rows with any empty cells":             "Drop rows with any NaN",
                "Fill numbers with the middle value (median)":  "Fill numeric with median",
                "Fill numbers with the average (mean)":         "Fill numeric with mean",
                "Fill text with the most common value":         "Fill categorical with mode",
                "Fill everything with 'Unknown' or 0":          "Fill all with 'Unknown'/0",
            }
            handle_missing = missing_map[handle_missing]
        else:
            drop_dup       = st.checkbox("Remove duplicate rows", value=True)
            fix_types      = st.checkbox("Auto-fix data types",   value=True)
            handle_missing = st.selectbox("Handle missing values", [
                "Keep as-is", "Drop rows with any NaN",
                "Fill numeric with median", "Fill numeric with mean",
                "Fill categorical with mode", "Fill all with 'Unknown'/0",
            ])
    with c2:
        strip_spaces   = st.checkbox(
            "Remove extra spaces from text" if mode == "simple" else "Strip whitespace from text",
            value=True)
        normalize_cols = st.checkbox(
            "Tidy up column names (remove spaces, lowercase)" if mode == "simple"
            else "Normalize column names (lowercase + underscores)",
            value=True)
        drop_thresh    = st.slider(
            "Drop columns that are more than X% empty" if mode == "simple"
            else "Drop columns with missing % above",
            0, 100, 80)

    btn_txt = "🧹 Fix My Data!" if mode == "simple" else "🧹 Apply Cleaning Pipeline"
    if st.button(btn_txt):
        with st.spinner("Cleaning…"):
            cleaned, rpt = proc.clean_data(df, drop_dup, fix_types, handle_missing,
                                           strip_spaces, normalize_cols, drop_thresh)
            st.session_state.df = cleaned
        st.success("✅ Done!")
        if mode == "simple":
            for line in rpt:
                st.markdown(f'<div class="good-box">✔️ {line}</div>', unsafe_allow_html=True)
        else:
            for line in rpt:
                st.markdown(f"- {line}")
        st.rerun()

    csv_bytes = st.session_state.df.to_csv(index=False).encode()
    st.download_button("⬇️ Download Cleaned Data (CSV)", csv_bytes, "cleaned_data.csv", "text/csv")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — AI CHAT
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    if mode == "simple":
        st.markdown("""
        <div class="good-box">
            💬 <strong>Ask Anything!</strong> Type a question in plain English. 
            The AI will answer based on your actual data. No coding needed.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="mode-banner-tech">
            🤖 <strong>AI Chat — Tech Mode</strong> — Multi-turn conversation with full statistical 
            context. Ask for Python code, hypothesis tests, model suggestions, or deep dives.
        </div>""", unsafe_allow_html=True)

    suggestions = proc.get_suggestions(df, mode)
    st.markdown("**Quick questions:**" if mode == "simple" else "**Suggested queries:**")
    scols = st.columns(min(len(suggestions), 4))
    for i, sug in enumerate(suggestions[:4]):
        with scols[i]:
            if st.button(sug, key=f"sug_{i}"):
                st.session_state.chat_history.append({"role": "user", "content": sug})
                with st.spinner("Thinking…"):
                    ctx = proc.build_context(df, mode)
                    ans = ollama.chat(f"{ctx}\n\nUser question: {sug}")
                st.session_state.chat_history.append({"role": "assistant", "content": ans})
                st.rerun()

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user"><div class="chat-label">You</div>{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-ai"><div class="chat-label">🧠 DataMind AI</div>{msg["content"]}</div>', unsafe_allow_html=True)

    placeholder = ("Ask me anything… e.g. 'What's the most common value in column X?'"
                   if mode == "simple"
                   else "e.g. 'Show me correlations', 'Detect outliers', 'Suggest ML features'…")
    user_q = st.chat_input(placeholder)
    if user_q:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.spinner("Mistral is thinking…"):
            ctx      = proc.build_context(df, mode)
            hist_txt = "\n".join(
                f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}"
                for m in st.session_state.chat_history[-6:]
            )
            ans = ollama.chat(f"{ctx}\n\nConversation:\n{hist_txt}\n\nAnswer the latest question.")
        st.session_state.chat_history.append({"role": "assistant", "content": ans})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []; st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — MY DASHBOARD  (edit title/note, remove, reorder, collapse, persist)
# ═══════════════════════════════════════════════════════════════════════════════

import json as _json
import os  as _os
import plotly.io as _pio

PERSIST_FILE = "datamind_dashboard.json"

def _save_dashboard_to_disk():
    try:
        records = []
        for entry in st.session_state.saved_charts:
            try:    fig_json = entry["fig"].to_json()
            except: fig_json = None
            records.append({"title": entry.get("title","Chart"),
                            "note":  entry.get("note",""),
                            "fig_json": fig_json})
        with open(PERSIST_FILE, "w") as f:
            _json.dump({"dash_title": st.session_state.get("dash_title_persist","My Dashboard"),
                        "charts": records}, f)
        return True
    except Exception as e:
        return False

def _load_dashboard_from_disk():
    if not _os.path.exists(PERSIST_FILE):
        return False
    try:
        with open(PERSIST_FILE) as f:
            data = _json.load(f)
        st.session_state["dash_title_persist"] = data.get("dash_title","My Dashboard")
        loaded = []
        for rec in data.get("charts",[]):
            if rec.get("fig_json"):
                try:
                    fig = _pio.from_json(rec["fig_json"])
                    loaded.append({"title": rec["title"], "note": rec["note"], "fig": fig})
                except: pass
        if loaded:
            st.session_state.saved_charts = loaded
            return True
        return False
    except: return False

# Auto-load from disk on first run only
if "dash_loaded" not in st.session_state:
    _load_dashboard_from_disk()
    st.session_state["dash_loaded"] = True

# ─────────────────────────────────────────────────────────────────────────────
with tab6:

    saved = st.session_state.saved_charts

    # ── TOP TOOLBAR ───────────────────────────────────────────────────────────
    st.markdown("### 📌 My Dashboard")

    tb1, tb2, tb3, tb4, tb5 = st.columns([3, 2, 1, 1, 1])
    with tb1:
        dash_title = st.text_input(
            "Dashboard name", 
            value=st.session_state.get("dash_title_persist","My Dashboard"),
            key="dash_title_input",
            placeholder="Enter dashboard name…"
        )
        st.session_state["dash_title_persist"] = dash_title

    with tb2:
        layout_choice = st.radio(
            "Layout", ["2 columns","1 column"], horizontal=True, key="dash_layout"
        )

    with tb3:
        if st.button("💾 Save", use_container_width=True,
                     help="Permanently save dashboard to disk — reloads on next app start"):
            ok = _save_dashboard_to_disk()
            if ok:
                st.success("✅ Saved!")
            else:
                st.error("Save failed")

    with tb4:
        if _os.path.exists(PERSIST_FILE):
            if st.button("📂 Reload", use_container_width=True,
                         help="Reload dashboard from last disk save"):
                st.session_state.saved_charts = []
                _load_dashboard_from_disk()
                st.rerun()

    with tb5:
        if st.button("🗑️ Clear", use_container_width=True,
                     help="Remove all charts from dashboard"):
            st.session_state.saved_charts = []
            if _os.path.exists(PERSIST_FILE):
                _os.remove(PERSIST_FILE)
            st.rerun()

    # ── Status bar ────────────────────────────────────────────────────────────
    disk_status = "💾 Saved to disk" if _os.path.exists(PERSIST_FILE) else "⚠️ Not saved yet"
    st.caption(f"{len(saved)} chart(s) on dashboard · {disk_status} · Click **💾 Save** to persist across restarts")
    st.divider()

    # ── EMPTY STATE ───────────────────────────────────────────────────────────
    if not saved:
        st.info("📊 No charts yet. Go to **Visualize → Auto Dashboard** or **Custom Chart Builder** and click **📌 Save to Dashboard** under any chart.")

        if _os.path.exists(PERSIST_FILE):
            st.markdown("**Found a saved dashboard on disk:**")
            if st.button("📂 Load Saved Dashboard", use_container_width=False):
                st.session_state.saved_charts = []
                if _load_dashboard_from_disk():
                    st.success("✅ Dashboard loaded!")
                    st.rerun()
                else:
                    st.error("Failed to load")

    else:
        # ── CHART GRID ────────────────────────────────────────────────────────
        n_cols    = 2 if layout_choice == "2 columns" else 1
        to_delete = None
        to_move   = None

        # Render in rows
        for row_start in range(0, len(saved), n_cols):
            row_entries = list(enumerate(saved))[row_start:row_start + n_cols]
            cols = st.columns(n_cols)

            for col_idx, (i, entry) in enumerate(row_entries):
                with cols[col_idx]:

                    # ── CARD TOP BAR ─────────────────────────────────────────
                    st.markdown(
                        f"<div style='background:#1c1c1f;border:1px solid #2a2a2e;"
                        f"border-radius:8px 8px 0 0;padding:.5rem .75rem;"
                        f"font-family:monospace;font-size:.7rem;color:#666670;'>"
                        f"📌 Chart {i+1} of {len(saved)}</div>",
                        unsafe_allow_html=True
                    )

                    # ── EDITABLE TITLE ────────────────────────────────────────
                    new_title = st.text_input(
                        f"Title",
                        value=entry.get("title","Chart"),
                        key=f"title_edit_{i}",
                        label_visibility="visible",
                    )
                    if new_title != entry.get("title",""):
                        st.session_state.saved_charts[i]["title"] = new_title

                    # ── ACTION BUTTONS ROW ────────────────────────────────────
                    ba, bb, bc, bd, be = st.columns([1,1,1,1,2])
                    with ba:
                        if i > 0:
                            if st.button("⬆️", key=f"up_{i}",
                                         help="Move up", use_container_width=True):
                                to_move = (i, "up")
                    with bb:
                        if i < len(saved)-1:
                            if st.button("⬇️", key=f"dn_{i}",
                                         help="Move down", use_container_width=True):
                                to_move = (i, "down")
                    with bc:
                        collapsed_key = f"collapsed_{i}"
                        if collapsed_key not in st.session_state:
                            st.session_state[collapsed_key] = False
                        is_collapsed = st.session_state[collapsed_key]
                        lbl = "🙈 Hide" if not is_collapsed else "👁️ Show"
                        if st.button(lbl, key=f"col_{i}",
                                     use_container_width=True):
                            st.session_state[collapsed_key] = not is_collapsed
                            st.rerun()
                    with bd:
                        if st.button("🗑️ Del", key=f"del_{i}",
                                     help="Remove this chart", use_container_width=True):
                            to_delete = i
                    with be:
                        st.caption(f"_{entry.get('title','')[:30]}_")

                    # ── CHART (collapsible) ───────────────────────────────────
                    if not st.session_state.get(f"collapsed_{i}", False):
                        st.plotly_chart(
                            entry["fig"],
                            use_container_width=True,
                            key=f"dash_chart_{i}"
                        )

                        # ── EDITABLE NOTE ─────────────────────────────────────
                        new_note = st.text_input(
                            "💬 Note (optional)",
                            value=entry.get("note",""),
                            key=f"note_edit_{i}",
                            placeholder="Add a note about this chart…",
                            label_visibility="visible",
                        )
                        if new_note != entry.get("note",""):
                            st.session_state.saved_charts[i]["note"] = new_note
                    else:
                        st.info(f"Chart hidden — click **👁️ Show** to expand")

                    st.markdown(
                        "<div style='border-bottom:1px solid #2a2a2e;margin:.75rem 0 1rem;'></div>",
                        unsafe_allow_html=True
                    )

        # Apply deferred move / delete
        if to_move is not None:
            idx, direction = to_move
            if direction == "up" and idx > 0:
                saved[idx-1], saved[idx] = saved[idx], saved[idx-1]
            elif direction == "down" and idx < len(saved)-1:
                saved[idx], saved[idx+1] = saved[idx+1], saved[idx]
            st.rerun()

        if to_delete is not None:
            st.session_state.saved_charts.pop(to_delete)
            for k in list(st.session_state.keys()):
                if k.startswith("collapsed_"):
                    del st.session_state[k]
            st.rerun()

        # ── EXPORT SECTION ────────────────────────────────────────────────────
        st.divider()
        st.markdown("#### 📤 Export")
        ex1, ex2, ex3 = st.columns(3)

        with ex1:
            if st.button("📥 Export as HTML file", use_container_width=True):
                from datetime import datetime
                now = datetime.now().strftime("%Y-%m-%d %H:%M")
                chart_divs = ""
                for i, entry in enumerate(saved):
                    try:
                        div = _pio.to_html(entry["fig"], full_html=False,
                                           include_plotlyjs=(i==0))
                        note_html = (f'<p class="note">{entry["note"]}</p>'
                                     if entry.get("note") else "")
                        chart_divs += f"""
                        <div class="chart-card">
                            <div class="chart-header">📌 {entry['title']}</div>
                            {div}{note_html}
                        </div>"""
                    except: pass

                html_out = f"""<!DOCTYPE html><html lang="en">
<head><meta charset="UTF-8"><title>{dash_title}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500&family=JetBrains+Mono:wght@400;500&display=swap');
  body{{margin:0;padding:0;background:#0e0e10;color:#e8e8ea;font-family:'Inter',sans-serif;font-size:14px;}}
  .header{{padding:1.8rem 2.5rem;border-bottom:1px solid #2a2a2e;}}
  .header h1{{font-family:'JetBrains Mono',monospace;font-size:1.1rem;font-weight:500;color:#e8e8ea;}}
  .header h1 span{{color:#4f7fff;}}
  .header p{{color:#666670;margin:.3rem 0 0;font-size:.72rem;}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(580px,1fr));gap:1rem;padding:1.5rem 2.5rem;max-width:1600px;margin:0 auto;}}
  .chart-card{{background:#161618;border:1px solid #2a2a2e;border-radius:6px;overflow:hidden;}}
  .chart-header{{padding:.5rem .9rem;font-family:'JetBrains Mono',monospace;font-size:.68rem;color:#666670;border-bottom:1px solid #2a2a2e;}}
  .note{{padding:.3rem .9rem .6rem;color:#666670;font-size:.75rem;margin:0;}}
  .footer{{text-align:center;padding:1.2rem;color:#3a3a40;font-size:.68rem;border-top:1px solid #2a2a2e;margin-top:1rem;}}
</style></head>
<body>
<div class="header">
  <h1>data<span>mind</span> &nbsp;·&nbsp; {dash_title}</h1>
  <p>exported {now} · ollama + mistral · local</p>
</div>
<div class="grid">{chart_divs}</div>
<div class="footer">datamind · no data sent externally</div>
</body></html>"""
                st.download_button(
                    "⬇️ Download HTML Dashboard",
                    html_out.encode(),
                    f"{dash_title.replace(' ','_')}.html",
                    "text/html",
                    use_container_width=True
                )

        with ex2:
            if st.button("💾 Save permanently to disk", use_container_width=True):
                if _save_dashboard_to_disk():
                    st.success(f"✅ {len(saved)} chart(s) saved to `{PERSIST_FILE}`")
                else:
                    st.error("❌ Save failed — check file permissions")

        with ex3:
            st.metric("Charts saved", len(saved))
            if _os.path.exists(PERSIST_FILE):
                sz = round(_os.path.getsize(PERSIST_FILE)/1024, 1)
                st.caption(f"💾 `{PERSIST_FILE}` ({sz} KB)")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — REPORT
# ═══════════════════════════════════════════════════════════════════════════════
with tab7:
    if mode == "simple":
        st.markdown("""
        <div class="good-box">
            📋 <strong>Export Your Report</strong> — Get a beautiful summary document 
            you can share with anyone, even people who don't use this tool.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div class="section-header">Export Full Analysis Report</div>',
                    unsafe_allow_html=True)

    fmt     = st.radio("Format", ["HTML (Interactive)", "Markdown"], horizontal=True)
    btn_txt = "📋 Create My Report" if mode == "simple" else "📋 Generate Technical Report"

    if st.button(btn_txt):
        with st.spinner("Building report…"):
            ai_sum = st.session_state.summary or ollama.chat(
                proc.build_summary_prompt(df, mode))
            figs = chart_gen.overview_charts(df)
            if fmt == "HTML (Interactive)":
                out = reporter.generate_html(df, ai_sum, figs, proc, mode)
                st.download_button("⬇️ Download HTML Report", out.encode(),
                                   "datamind_report.html", "text/html")
            else:
                out = reporter.generate_markdown(df, ai_sum, proc, mode)
                st.download_button("⬇️ Download Markdown Report", out.encode(),
                                   "datamind_report.md", "text/markdown")
            st.success("Report ready — click the download button above!")