"""
Shared HTML-rendering helpers for the banking decision-support theme
(navy / white / gold / light grey). Keeps every page's cards, metrics,
and badges visually consistent.
"""

import streamlit as st


def load_css(path: str) -> None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"Stylesheet not found at '{path}'. The app will still run, "
                   f"but without the custom banking theme.")


def render_card_open(title: str = None) -> None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    if title:
        st.markdown(f'<div class="section-label">{title}</div>', unsafe_allow_html=True)


def render_card_close() -> None:
    st.markdown('</div>', unsafe_allow_html=True)


def render_metric_card(label: str, value: str, tone: str = "", sub: str = "") -> None:
    tone_class = {"low": "risk-low", "medium": "risk-medium", "high": "risk-high"}.get(tone, "")
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value {tone_class}">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(text: str, tone: str) -> str:
    tone_class = {"approve": "badge-approve", "review": "badge-review", "reject": "badge-reject"}.get(tone, "badge-review")
    return f'<span class="badge {tone_class}">{text}</span>'


def render_insight_row(text: str) -> None:
    st.markdown(f'<div class="insight-row">{text}</div>', unsafe_allow_html=True)
