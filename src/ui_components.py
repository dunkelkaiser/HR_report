import streamlit as st
import pandas as pd
import base64

def render_hero_banner(title: str, subtitle: str, badge_text: str = "HR Analytics & ML Intelligence"):
    """
    Renders an executive hero banner.
    """
    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-badge">{badge_text}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)

def render_kpi_card(label: str, value: str, subtext: str = "", variant: str = "default"):
    """
    Renders a glassmorphic KPI metric card.
    variant options: 'default', 'warning', 'danger', 'success'
    """
    st.markdown(f"""
    <div class="kpi-container {variant}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {f'<div class="kpi-subtext">{subtext}</div>' if subtext else ''}
    </div>
    """, unsafe_allow_html=True)

def render_callout(text: str, callout_type: str = "info"):
    """
    Renders a styled callout message box.
    callout_type: 'info', 'warning', 'danger'
    """
    st.markdown(f"""
    <div class="hr-callout {callout_type}">
        {text}
    </div>
    """, unsafe_allow_html=True)

def render_section_header(title: str, subtitle: str = ""):
    """
    Renders a clean styled section header.
    """
    st.markdown(f"""
    <div class="section-header">
        <h2>{title}</h2>
        {f'<p>{subtitle}</p>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)

def get_csv_download_link(df: pd.DataFrame, filename: str = "hr_at_risk_employees.csv", text: str = "📥 Descargar Dataset (CSV)"):
    """
    Generates a direct download link for DataFrames.
    """
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}" class="stDownloadButton" style="display:inline-block;padding:0.5rem 1rem;background-color:#4f46e5;color:white;border-radius:8px;text-decoration:none;font-weight:600;margin-top:0.5rem;">{text}</a>'
