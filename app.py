import streamlit as st
import pandas as pd
import numpy as np
import os
import re
from dotenv import load_dotenv
import llm_utils
import io
import textwrap

def sanitize_code(code: str) -> str:
    """Clean up LLM-generated code so it can be safely exec'd."""
    # Remove null bytes
    code = code.replace('\x00', '')
    # Strip markdown fences
    lines = code.strip().split('\n')
    if lines and lines[0].startswith('```'):
        lines = lines[1:]
    if lines and lines[-1].strip() == '```':
        lines = lines[:-1]
    code = '\n'.join(lines)
    # Unwrap function definitions: detect def ...df... and dedent the body
    stripped_lines = code.strip().split('\n')
    if stripped_lines and stripped_lines[0].strip().startswith('def '):
        # Find the function body (everything after the def line)
        body_lines = stripped_lines[1:]
        # Remove any trailing 'return df' line
        body_lines = [l for l in body_lines if l.strip() not in ('return df', 'return df.copy()')]
        code = textwrap.dedent('\n'.join(body_lines))
    else:
        # Just strip return statements
        code = '\n'.join(l for l in stripped_lines if l.strip() not in ('return df', 'return df.copy()'))
    return code.strip()

# --- Config ---
st.set_page_config(page_title="DataScrub AI", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")

# Robust .env loading
from pathlib import Path
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

# --- Premium Dark Theme CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        background: linear-gradient(160deg, #0a0a0f 0%, #111128 40%, #0d1117 100%);
        font-family: 'Inter', sans-serif;
    }

    /* Hide default header & footer */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}

    /* Hero Header */
    .hero-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
    }
    .hero-header h1 {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #8b8fa3;
        font-size: 1.05rem;
        font-weight: 300;
        letter-spacing: 0.02em;
    }

    /* Glass Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(12px);
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(102, 126, 234, 0.3);
        box-shadow: 0 0 30px rgba(102, 126, 234, 0.08);
    }

    /* Step Badge */
    .step-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.8rem;
    }
    .step-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 8px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-size: 0.8rem;
        font-weight: 700;
    }
    .step-title {
        color: #e2e8f0;
        font-size: 1.15rem;
        font-weight: 600;
        letter-spacing: -0.01em;
    }

    /* Metric Cards */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin-top: 0.8rem;
    }
    .metric-card {
        flex: 1;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.08));
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #a5b4fc;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #8b8fa3;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.2rem;
    }

    /* Provider Pill */
    .provider-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.35rem 0.9rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .provider-gemini {
        background: rgba(66, 133, 244, 0.12);
        border: 1px solid rgba(66, 133, 244, 0.3);
        color: #93bbfc;
    }
    .provider-openai {
        background: rgba(16, 163, 127, 0.12);
        border: 1px solid rgba(16, 163, 127, 0.3);
        color: #6ee7b7;
    }

    /* Issue Cards */
    .issue-item {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 0.7rem 1rem;
        margin-bottom: 0.5rem;
        transition: background 0.2s;
    }
    .issue-item:hover {
        background: rgba(255, 255, 255, 0.04);
    }

    /* Status Indicator */
    .status-bar {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 10px;
        font-size: 0.85rem;
        font-weight: 500;
        margin: 0.5rem 0;
    }
    .status-info {
        background: rgba(99, 102, 241, 0.1);
        border: 1px solid rgba(99, 102, 241, 0.2);
        color: #a5b4fc;
    }
    .status-success {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.2);
        color: #6ee7b7;
    }
    .status-warn {
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.2);
        color: #fcd34d;
    }

    /* Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.2em;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        letter-spacing: 0.01em;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button[kind="primary"] {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    .stButton>button[kind="primary"]:hover {
        box-shadow: 0 6px 25px rgba(102, 126, 234, 0.5);
        transform: translateY(-1px);
    }

    /* Dataframe styling */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Text area */
    .stTextArea textarea {
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        background: rgba(255, 255, 255, 0.03) !important;
        color: #e2e8f0 !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stTextArea textarea:focus {
        border-color: rgba(102, 126, 234, 0.5) !important;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.15) !important;
    }

    /* Selectbox */
    .stSelectbox > div > div {
        border-radius: 12px !important;
    }

    /* File uploader */
    .stFileUploader > div {
        border-radius: 12px !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        border-radius: 12px !important;
        font-weight: 500;
    }

    /* Download button */
    .stDownloadButton>button {
        background: linear-gradient(135deg, #10b981, #059669) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
    }
    .stDownloadButton>button:hover {
        box-shadow: 0 6px 25px rgba(16, 185, 129, 0.5);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        font-weight: 500;
    }

    /* Checkbox */
    .stCheckbox label {
        font-size: 0.9rem;
    }

    /* Caption */
    .comparison-label {
        text-align: center;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 600;
        padding: 0.4rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
    }
    .label-before {
        color: #f87171;
        background: rgba(248, 113, 113, 0.08);
        border: 1px solid rgba(248, 113, 113, 0.15);
    }
    .label-after {
        color: #34d399;
        background: rgba(52, 211, 153, 0.08);
        border: 1px solid rgba(52, 211, 153, 0.15);
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.2); }
</style>
""", unsafe_allow_html=True)

# --- Session State Init ---
for key in ['df', 'issues', 'df_cleaned', 'cleaning_code']:
    if key not in st.session_state:
        st.session_state[key] = None

# --- Top Bar: Provider + Upload ---
top_col1, top_col2, top_col3 = st.columns([2, 2, 1])

with top_col1:
    provider = st.selectbox(
        "🤖 LLM Provider",
        options=["Gemini", "OpenAI"],
        index=0,
        label_visibility="collapsed"
    )
    provider_key = provider.lower()
    pill_class = "provider-gemini" if provider_key == "gemini" else "provider-openai"
    pill_icon = "✦" if provider_key == "gemini" else "◈"

with top_col2:
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    if uploaded_file and st.session_state['df'] is None:
        try:
            st.session_state['df'] = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Read error: {e}")

with top_col3:
    st.markdown(f'<div class="provider-pill {pill_class}">{pill_icon} {provider}</div>', unsafe_allow_html=True)

# API Key
if provider_key == "gemini":
    api_key = os.getenv("GOOGLE_API_KEY")
    key_label = "GOOGLE_API_KEY"
else:
    api_key = os.getenv("OPENAI_API_KEY")
    key_label = "OPENAI_API_KEY"

# --- Hero Header ---
st.markdown("""
<div class="hero-header">
    <h1>⚡ DataScrub AI</h1>
    <div class="hero-subtitle">Intelligent data cleaning powered by AI — from audit to execution</div>
</div>
""", unsafe_allow_html=True)

if not api_key:
    st.markdown(f'<div class="status-bar status-warn">⚠️ {provider} API key not found — check your .env file (variable {key_label})</div>', unsafe_allow_html=True)
    st.stop()

if st.session_state['df'] is None:
    st.markdown("""
    <div class="glass-card" style="text-align:center; padding: 3rem;">
        <div style="font-size: 3rem; margin-bottom: 0.5rem;">📂</div>
        <div style="color: #8b8fa3; font-size: 1.1rem;">Drop a CSV file above to begin</div>
        <div style="color: #4b5072; font-size: 0.85rem; margin-top: 0.3rem;">Your data stays local — nothing is stored</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ═══════════════════════════════════════════════
# STEP 1: Data Preview
# ═══════════════════════════════════════════════
st.markdown("""
<div class="glass-card">
    <div class="step-badge">
        <span class="step-number">1</span>
        <span class="step-title">Data Preview</span>
    </div>
""", unsafe_allow_html=True)

rows, cols = st.session_state['df'].shape
st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-value">{rows:,}</div>
            <div class="metric-label">Rows</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{cols}</div>
            <div class="metric-label">Columns</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{st.session_state['df'].isnull().sum().sum():,}</div>
            <div class="metric-label">Missing Values</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{st.session_state['df'].duplicated().sum():,}</div>
            <div class="metric-label">Duplicates</div>
        </div>
    </div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

with st.expander("📊 View raw data"):
    st.dataframe(st.session_state['df'], width='stretch')

# ═══════════════════════════════════════════════
# STEP 2: AI Audit
# ═══════════════════════════════════════════════
st.markdown("""
<div class="glass-card">
    <div class="step-badge">
        <span class="step-number">2</span>
        <span class="step-title">AI Audit & Validation</span>
    </div>
""", unsafe_allow_html=True)

if st.button(f"🔍 Run AI Analysis", type="primary", key="btn_analyze"):
    with st.spinner(f"{provider} is analyzing your dataset..."):
        issues = llm_utils.analyze_dataframe(st.session_state['df'], api_key, provider=provider_key)
        st.session_state['issues'] = issues

st.markdown('</div>', unsafe_allow_html=True)

# Issues display
selected_issues = []
if st.session_state['issues']:
    st.markdown(f"""
    <div class="status-bar status-info">
        🔎 {len(st.session_state['issues'])} issue(s) detected — uncheck any you want to skip
    </div>
    """, unsafe_allow_html=True)

    for i, issue in enumerate(st.session_state['issues']):
        is_checked = st.checkbox(
            f"**{issue.get('column', 'Unknown')}** — {issue.get('issue', 'No description')} → `{issue.get('action', 'N/A')}`",
            value=True,
            key=f"issue_{i}"
        )
        if is_checked:
            selected_issues.append(issue)

    st.caption(f"✅ {len(selected_issues)} / {len(st.session_state['issues'])} actions selected")

    # ═══════════════════════════════════════════════
    # STEP 3: Auto Clean
    # ═══════════════════════════════════════════════
    st.markdown("""
    <div class="glass-card">
        <div class="step-badge">
            <span class="step-number">3</span>
            <span class="step-title">Automatic Cleaning</span>
        </div>
    """, unsafe_allow_html=True)

    if st.button(f"✨ Generate & Execute Cleaning Code", type="primary", key="btn_clean"):
        with st.spinner(f"Generating cleaning script via {provider}..."):
            code = llm_utils.generate_cleaning_code(st.session_state['df'], selected_issues, api_key, provider=provider_key)
            code = sanitize_code(code)
            st.session_state['cleaning_code'] = code

            try:
                local_scope = {'df': st.session_state['df'].copy(), 'pd': pd, 'np': np, 're': re}
                exec(code, {}, local_scope)
                st.session_state['df_cleaned'] = local_scope['df']
                st.balloons()
            except Exception as e:
                st.error(f"Execution error: {e}")

    st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════
if st.session_state['df_cleaned'] is not None:
    st.markdown("""
    <div class="glass-card">
        <div class="step-badge">
            <span class="step-number">✓</span>
            <span class="step-title">Results</span>
        </div>
    """, unsafe_allow_html=True)

    # Metrics comparison
    orig_rows, orig_cols = st.session_state['df'].shape
    clean_rows, clean_cols = st.session_state['df_cleaned'].shape
    removed = orig_rows - clean_rows
    orig_nulls = st.session_state['df'].isnull().sum().sum()
    clean_nulls = st.session_state['df_cleaned'].isnull().sum().sum()

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-value">{clean_rows:,}</div>
            <div class="metric-label">Clean Rows</div>
        </div>
        <div class="metric-card">
            <div class="metric-value" style="color: #f87171;">{removed:,}</div>
            <div class="metric-label">Rows Removed</div>
        </div>
        <div class="metric-card">
            <div class="metric-value" style="color: #34d399;">{orig_nulls - clean_nulls:,}</div>
            <div class="metric-label">Nulls Fixed</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Code expander
    with st.expander("🧑‍💻 View generated Python code"):
        st.code(st.session_state['cleaning_code'], language='python')

    # Before / After comparison
    col_before, col_after = st.columns(2)
    with col_before:
        st.markdown('<div class="comparison-label label-before">🔴 Before</div>', unsafe_allow_html=True)
        st.dataframe(st.session_state['df'], width='stretch')
    with col_after:
        st.markdown('<div class="comparison-label label-after">🟢 After</div>', unsafe_allow_html=True)
        st.dataframe(st.session_state['df_cleaned'], width='stretch')

    # Export
    csv = st.session_state['df_cleaned'].to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Clean CSV",
        data=csv,
        file_name="clean_data.csv",
        mime="text/csv",
    )

    # ═══════════════════════════════════════════════
    # STEP 4: Manual Adjustment
    # ═══════════════════════════════════════════════
    st.markdown("""
    <div class="glass-card">
        <div class="step-badge">
            <span class="step-number">4</span>
            <span class="step-title">Manual Adjustment</span>
        </div>
        <div style="color: #8b8fa3; font-size: 0.9rem; margin-bottom: 0.8rem;">
            Not happy with the result? Tell the AI what to change.
        </div>
    """, unsafe_allow_html=True)

    adjustment_prompt = st.text_area(
        "Describe the adjustment:",
        placeholder="e.g. 'Remove rows where Quantity is 0', 'Rename Price to Unit_Price', 'Fill missing emails with N/A'...",
        height=100,
        key="adjustment_prompt",
        label_visibility="collapsed"
    )

    if st.button("🔄 Apply Adjustment", type="primary", key="btn_adjust") and adjustment_prompt:
        with st.spinner(f"Generating adjustment via {provider}..."):
            adj_code = llm_utils.generate_adjustment_code(
                st.session_state['df_cleaned'],
                adjustment_prompt,
                st.session_state.get('cleaning_code', ''),
                api_key,
                provider=provider_key
            )
            adj_code = sanitize_code(adj_code)

            with st.expander("View adjustment code", expanded=True):
                st.code(adj_code, language='python')

            try:
                local_scope = {'df': st.session_state['df_cleaned'].copy(), 'pd': pd, 'np': np, 're': re}
                exec(adj_code, {}, local_scope)
                st.session_state['df_cleaned'] = local_scope['df']
                st.session_state['cleaning_code'] = st.session_state.get('cleaning_code', '') + '\n\n# --- Adjustment ---\n' + adj_code
                st.rerun()
            except Exception as e:
                st.error(f"Adjustment error: {e}")

    st.markdown('</div>', unsafe_allow_html=True)
