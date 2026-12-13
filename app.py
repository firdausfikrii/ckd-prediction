"""Aplikasi Streamlit demonstrasi klasifikasi CKD dengan Decision Tree."""
from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

import ckd_core as core

DISCLAIMER = ("Aplikasi ini adalah implementasi akademik, <b>bukan alat diagnosis medis</b> "
              "dan bukan pengganti pemeriksaan atau konsultasi tenaga kesehatan.")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, p, label, input, textarea, button, h1, h2, h3, h4, li, td, th, [data-testid="stMetricValue"],
[data-baseweb="select"] div { font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif; }
.stApp { background: #F4F8F9; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1080px; padding-top: 2rem; padding-bottom: 3rem; }

section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E1EAED; }
.brand { display:flex; align-items:center; gap:10px; margin: 4px 0 18px; }
.brand .logo { width:38px; height:38px; border-radius:11px; background:linear-gradient(135deg,#0F6E78,#1FA3A8);
  display:flex; align-items:center; justify-content:center; font-size:20px; }
.brand b { font-size:17px; color:#0E3B43; display:block; line-height:1.1; }
.brand span { font-size:12px; color:#6B7F87; }
section[data-testid="stSidebar"] [role="radiogroup"] label { padding: 9px 12px; border-radius: 10px; width: 100%; }
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #EAF3F4; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #DDEEF0; }
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
section[data-testid="stSidebar"] [role="radiogroup"] p { font-weight: 600; color: #0E3B43; }

.hero { background: linear-gradient(120deg, #0E3B43 0%, #0F6E78 70%, #1B8F95 100%); color: #fff;
  border-radius: 22px; padding: 34px 38px; margin-bottom: 22px; }
.hero h1 { color:#fff; font-size: 2.1rem; font-weight: 800; margin: 0 0 8px; padding: 0; letter-spacing: -0.5px; }
.hero p { color: #D4ECEE; font-size: 1.02rem; margin: 0; max-width: 640px; line-height: 1.6; }
.chips { margin-top: 18px; display:flex; flex-wrap:wrap; gap:8px; }
.chip { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); color:#fff;
  padding: 5px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600; }
.hero.small { padding: 22px 30px; }
.hero.small h1 { font-size: 1.6rem; margin-bottom: 4px; }

.notice { background:#FFF7E6; border:1px solid #F3DDAA; color:#6B4E0A; border-radius:14px;
  padding: 12px 16px; font-size: 13.5px; margin: 0 0 20px; line-height: 1.55; }
.section-title { font-size: 1.15rem; font-weight: 700; color:#0E3B43; margin: 26px 0 4px; }
.section-sub { color:#6B7F87; font-size: 13.5px; margin: 0 0 12px; }

.feature { background:#fff; border:1px solid #E1EAED; border-radius:16px; padding:18px 20px; height:100%;
  box-shadow: 0 1px 2px rgba(14,59,67,.04); }
.feature .ico { font-size: 22px; width:42px; height:42px; border-radius:12px; background:#E3F1F2;
  display:flex; align-items:center; justify-content:center; margin-bottom:10px; }
.feature b { color:#0E3B43; font-size:15px; }
.feature p { color:#5B6F77; font-size:13.5px; margin:4px 0 0; line-height:1.5; }

[data-testid="stMetric"] { background:#fff; border:1px solid #E1EAED; border-radius:16px; padding:16px 18px;
  box-shadow: 0 1px 2px rgba(14,59,67,.04); }
[data-testid="stMetricLabel"] p { color:#6B7F87; font-size: 13px; font-weight:600; }
[data-testid="stMetricValue"] { color:#0F6E78; font-weight:800; }

[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-radius:16px !important; border-color:#E1EAED !important; }
.grp { font-weight:700; color:#0E3B43; font-size:15px; margin-bottom:2px; }
.code { font-family: ui-monospace, Consolas, monospace; font-size: 11.5px; color:#8AA0A8; }

.stButton > button, .stDownloadButton > button { border-radius: 12px; font-weight: 700; padding: 0.6rem 1.4rem; border:1px solid #CFE0E4; }
.stButton > button[kind="primary"] { background:#0F6E78; border-color:#0F6E78; color:#fff; }
.stButton > button[kind="primary"]:hover { background:#0C5B64; border-color:#0C5B64; }
.stButton > button[kind="primary"]:disabled { background:#B9D3D7; border-color:#B9D3D7; color:#fff; }

.result { border-radius: 22px; padding: 28px 32px; margin: 14px 0 8px; color:#fff; }
.result.ckd { background: linear-gradient(120deg, #9A3B26, #D9644A); }
.result.not { background: linear-gradient(120deg, #0E3B43, #1B8F95); }
.result small { opacity:.85; font-weight:600; letter-spacing:.4px; text-transform:uppercase; font-size:12px; }
.result h2 { color:#fff; font-size: 2.6rem; font-weight:800; margin: 4px 0 14px; padding:0; }
.bar { background: rgba(255,255,255,.25); border-radius: 999px; height: 10px; margin: 4px 0 12px; overflow:hidden; }
.bar > div { background:#fff; height:100%; border-radius:999px; }
.result .row { display:flex; justify-content:space-between; font-size:14px; font-weight:600; }
.explain { background:#fff; border:1px solid #E1EAED; border-radius:14px; padding:14px 18px; color:#3E525A;
  font-size:13.5px; line-height:1.6; margin-top:12px; }

[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border:1px solid #E1EAED; }
[data-testid="stFileUploader"] section { border-radius: 14px; background:#fff; border: 1.5px dashed #9CC3C8; }
.foot { text-align:center; color:#8AA0A8; font-size:12px; margin-top: 36px; }

:root, .stApp { color-scheme: light; }
.stApp :is(p, label, li, h1, h2, h3, h4, td, th, summary) { color: #1B2A33; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: #5B6F77; }
header[data-testid="stHeader"] { background: #F4F8F9; }
header[data-testid="stHeader"] * { color: #0E3B43; }
.stApp code { background: #E3F1F2; color: #0E3B43; border-radius: 6px; padding: 1px 6px; }
.stApp [data-baseweb="input"], .stApp [data-baseweb="select"] > div, .stApp input, .stApp textarea
  { background: #EEF3F5; color: #1B2A33; }
.stApp [data-baseweb="input"] button { background: transparent; color: #1B2A33; }
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul { background: #FFFFFF; }
[data-baseweb="popover"] li, [data-baseweb="popover"] [role="option"], [data-baseweb="popover"] li * { color: #1B2A33; }
[data-baseweb="popover"] li:hover { background: #EAF3F4; }
.stApp [data-testid="stTooltipContent"], .stApp [data-testid="stTooltipContent"] * { color: #1B2A33; }
.stApp .stButton > button:not([kind="primary"]), .stApp .stDownloadButton > button,
.stApp [data-testid="stFileUploader"] button { background: #FFFFFF; color: #0E3B43; border: 1px solid #CFE0E4; }
.stApp .stButton > button:not([kind="primary"]) *, .stApp .stDownloadButton > button *,
.stApp [data-testid="stFileUploader"] button * { color: #0E3B43; }
.stApp .stButton > button[kind="primary"] * { color: #FFFFFF; }
.stApp [data-testid="stFileUploader"] section, .stApp [data-testid="stFileUploader"] section * { color: #3E525A; }
.stApp [data-testid="stFileUploader"] button, .stApp [data-testid="stFileUploader"] button * { color: #0E3B43; }
.stApp [data-testid="stExpander"] { background:#fff; border-color:#E1EAED; }
.stApp [data-testid="stExpander"] summary { background:#fff; }
.stApp [data-testid="stSidebar"] { color-scheme: light; }
.stApp .hero, .stApp .hero h1, .stApp .hero .chip { color: #FFFFFF; }
.stApp .hero p { color: #D4ECEE; }
.stApp .notice, .stApp .notice * { color: #6B4E0A; }
.stApp .result, .stApp .result * { color: #FFFFFF; }
.stApp .section-title { color: #0E3B43; }
.stApp .section-sub { color: #5B6F77; }
.stApp .feature b, .stApp .grp, .stApp .brand b { color: #0E3B43; }
.stApp .feature p, .stApp .explain, .stApp .explain * { color: #3E525A; }
.stApp .brand span { color: #5B6F77; }
.stApp .code { color: #6B7F87; }
.stApp .foot { color: #6B7F87; }
.stApp [data-testid="stMetricLabel"] p { color: #5B6F77; }
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] * { color: #0F6E78; }
.stApp section[data-testid="stSidebar"] [role="radiogroup"] p { color: #0E3B43; }
/* Paksa tampilan terang agar tetap terbaca di perangkat bermode gelap */
:root, .stApp { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background:#F4F8F9 !important; }
[data-testid="stHeader"], header[data-testid="stHeader"] { background:#F4F8F9 !important; color:#1B2A33 !important; }
[data-testid="stHeader"] *, [data-testid="stToolbar"] * { color:#1B2A33 !important; }
[data-testid="stDecoration"] { display:none !important; }
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div { background:#FFFFFF !important; }
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stRadio"] p,
.stApp [data-testid="stMarkdownContainer"] { color:#1B2A33 !important; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color:#5B6F77 !important; }
.stApp .brand b, .stApp section[data-testid="stSidebar"] [role="radiogroup"] p { color:#0E3B43 !important; }
.stApp .brand span { color:#6B7F87 !important; }
.stApp .hero, .stApp .hero h1, .stApp .chip { color:#FFFFFF !important; }
.stApp .hero p { color:#D4ECEE !important; }
.stApp .notice, .stApp .notice b { color:#6B4E0A !important; }
.stApp .section-title, .stApp .grp, .stApp .feature b { color:#0E3B43 !important; }
.stApp .section-sub, .stApp .feature p { color:#5B6F77 !important; }
.stApp .code { color:#6B7F87 !important; }
.stApp .explain, .stApp .explain b { color:#3E525A !important; }
.stApp .result, .stApp .result h2, .stApp .result small, .stApp .result span { color:#FFFFFF !important; }
.stApp .foot { color:#6B7F87 !important; }
.stApp [data-testid="stMetric"] { background:#FFFFFF !important; }
.stApp [data-testid="stMetricLabel"] p { color:#5B6F77 !important; }
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] * { color:#0F6E78 !important; }
.stApp [data-testid="stVerticalBlockBorderWrapper"] { background:#FFFFFF !important; }
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="select"] > div {
  background:#EEF3F5 !important; border-color:#D5E2E6 !important; }
.stApp [data-baseweb="input"] input, .stApp [data-baseweb="select"] div, .stApp [data-baseweb="select"] input {
  color:#1B2A33 !important; -webkit-text-fill-color:#1B2A33 !important; }
.stApp [data-baseweb="input"] button { background:#EEF3F5 !important; color:#1B2A33 !important; }
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul { background:#FFFFFF !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color:#1B2A33 !important; background:#FFFFFF !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li:hover * { background:#EAF3F4 !important; }
.stApp .stButton > button, .stApp .stDownloadButton > button { background:#FFFFFF !important; color:#0E3B43 !important; border:1px solid #BCD3D8 !important; }
.stApp .stButton > button *, .stApp .stDownloadButton > button * { color:#0E3B43 !important; }
.stApp .stButton > button[kind="primary"] { background:#0F6E78 !important; border-color:#0F6E78 !important; }
.stApp .stButton > button[kind="primary"] * { color:#FFFFFF !important; }
.stApp .stButton > button[kind="primary"]:disabled { background:#B9D3D7 !important; border-color:#B9D3D7 !important; }
.stApp [data-testid="stFileUploader"] section, .stApp [data-testid="stFileUploader"] section * { background:#FFFFFF !important; color:#1B2A33 !important; }
.stApp [data-testid="stFileUploader"] button { background:#FFFFFF !important; border:1px solid #BCD3D8 !important; }
.stApp [data-testid="stExpander"] details, .stApp [data-testid="stExpander"] summary { background:#FFFFFF !important; color:#1B2A33 !important; }
.stApp [data-testid="stExpander"] summary * { color:#1B2A33 !important; }
.stApp table, .stApp th, .stApp td { color:#1B2A33 !important; background:#FFFFFF !important; border-color:#E1EAED !important; }
.stApp [data-testid="stAlert"] { background:#FFF7E6 !important; }
.stApp [data-testid="stAlert"] * { color:#4A3708 !important; }
.stApp [data-testid="stCode"], .stApp pre, .stApp code { background:#E8F1F3 !important; color:#0E3B43 !important; }
.stApp [data-testid="stMarkdownContainer"] code { background:#E3F1F2 !important; color:#0E3B43 !important; }
/* warna pilihan: radio, checkbox, progress */
.stApp [data-baseweb="radio"] > div:first-child { background-color:#FFFFFF !important; border-color:#9CC3C8 !important; }
.stApp [data-baseweb="radio"]:has(input:checked) > div:first-child { background-color:#0F6E78 !important; border-color:#0F6E78 !important; }
.stApp [data-baseweb="radio"]:has(input:checked) > div:first-child > div { background-color:#FFFFFF !important; }
.stApp [data-baseweb="checkbox"] > span:first-child { background-color:#FFFFFF !important; border-color:#9CC3C8 !important; }
.stApp [data-baseweb="checkbox"]:has(input:checked) > span:first-child { background-color:#0F6E78 !important; border-color:#0F6E78 !important; }
.stApp [data-testid="stProgress"] div[role="progressbar"] { background:#D5E6E9 !important; }
.stApp [data-testid="stProgress"] div[role="progressbar"] > div { background:#0F6E78 !important; }
.stMainBlockContainer, .block-container { padding-top: 4.5rem !important; }
.stApp [data-testid="stNumberInputContainer"] { background:#EEF3F5 !important; border:1px solid #D5E2E6 !important; border-radius:10px !important; overflow:hidden; }
.stApp [data-testid="stNumberInputContainer"] input { background:transparent !important; color:#1B2A33 !important; -webkit-text-fill-color:#1B2A33 !important; }
.stApp input::placeholder { color:#7A8F97 !important; -webkit-text-fill-color:#7A8F97 !important; opacity:1 !important; }
.stApp [data-testid="stNumberInputContainer"] button, .stApp [data-testid="stNumberInputStepUp"], .stApp [data-testid="stNumberInputStepDown"] {
  background:#E2ECEF !important; color:#1B2A33 !important; border:0 !important; }
.stApp [data-testid="stNumberInputContainer"] button * { color:#1B2A33 !important; fill:#1B2A33 !important; }
.stApp [data-testid="stTooltipIcon"] svg { color:#6B7F87 !important; }
.stApp [data-testid="stSidebarCollapseButton"] *, .stApp [data-testid="stExpandSidebarButton"] * { color:#5B6F77 !important; }
.stApp [data-testid="stRadioOption"] > div > div:first-child { background:#FFFFFF !important; border:2px solid #9CC3C8 !important; border-radius:50% !important; }
.stApp [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child { background:#0F6E78 !important; border-color:#0F6E78 !important; }
.stApp [data-testid="stRadioOption"] > div > div:first-child > div { background:transparent !important; }
.stApp [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div { background:#FFFFFF !important; }
.stApp [data-testid="stCheckbox"] label > div:first-of-type { background:#FFFFFF !important; border:2px solid #9CC3C8 !important; border-radius:5px !important; }
.stApp [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type { background:#0F6E78 !important; border-color:#0F6E78 !important; }
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"] > div { background:#EEF3F5 !important; }
.stApp [data-testid="stSelectbox"] svg:not([fill="none"]) { color:#5B6F77 !important; fill:#5B6F77 !important; }
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] div, .stApp [data-testid="stSelectbox"] input { background:#EEF3F5 !important; color:#1B2A33 !important; -webkit-text-fill-color:#1B2A33 !important; }
.stApp [data-testid="stSelectbox"] input::placeholder { color:#7A8F97 !important; -webkit-text-fill-color:#7A8F97 !important; }
[role="listbox"], [role="listbox"] > *, [role="option"], [role="option"] * { background:#FFFFFF !important; color:#1B2A33 !important; }
[role="option"]:hover, [role="option"]:hover *, [role="option"][aria-selected="true"], [role="option"][aria-selected="true"] * { background:#E3F1F2 !important; }
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] * { background:#FFFFFF !important; color:#1B2A33 !important; }
.stApp [data-testid="stNumberInputContainer"] div { background:transparent !important; }
.stApp [data-testid="stNumberInputContainer"] > div > svg, .stApp [data-testid="stNumberInputContainer"] svg { color:#5B6F77 !important; fill:#5B6F77 !important; }
.stApp [data-testid="stTooltipIcon"], .stApp [data-testid="stTooltipIcon"] * { opacity:1 !important; color:#6B7F87 !important; background:transparent !important; }
.stApp [data-testid="stNumberInputContainer"] svg { background:transparent !important; }
.stApp [data-testid="stTooltipIcon"] svg[fill="none"] { stroke:#6B7F87 !important; color:#6B7F87 !important; }
.stApp [data-testid="stTooltipIcon"] svg:not([fill="none"]) { color:#6B7F87 !important; fill:#6B7F87 !important; stroke:none !important; }
.stApp svg path[fill="none"] { fill:none !important; }
.stApp [data-testid="stSelectbox"] div:has(> button), .stApp [data-testid="stSelectbox"] div:has(> svg), .stApp [data-testid="stSelectbox"] button { background:#EEF3F5 !important; }
</style>
"""


@st.cache_resource(show_spinner=False)
def get_artifacts():
    return core.load_artifacts()


def try_artifacts():
    try:
        return (*get_artifacts(), None)
    except core.InputError as exc:
        return None, None, exc.messages[0]


def hero(title, text, chips=(), small=False):
    badges = "".join(f"<span class='chip'>{c}</span>" for c in chips)
    st.markdown(f"<div class='hero{' small' if small else ''}'><h1>{title}</h1><p>{text}</p>"
                f"<div class='chips'>{badges}</div></div>", unsafe_allow_html=True)


def notice():
    st.markdown(f"<div class='notice'>⚠️ {DISCLAIMER}</div>", unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f"<div class='section-title'>{title}</div>"
                + (f"<div class='section-sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


def show_errors(messages, limit=20):
    st.error("Data belum dapat diprediksi:\n\n" + "\n".join(f"- {m}" for m in messages[:limit]))
    if len(messages) > limit:
        st.caption(f"...dan {len(messages) - limit} masalah lainnya.")


def show_metrics(metrics):
    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    cols[1].metric("Precision (CKD)", f"{metrics['precision']:.2f}")
    cols[2].metric("Recall (CKD)", f"{metrics['recall']:.2f}")
    cols[3].metric("F1-Score (CKD)", f"{metrics['f1']:.2f}")
    st.caption("Hasil eksperimen pada 80 data testing. Bukan jaminan performa untuk data baru.")


def explain_results():
    st.markdown(
        "<div class='explain'><b>Cara membaca hasil.</b> 'CKD' atau 'Not CKD' adalah kelas yang dipilih "
        "model berdasarkan pola pada data latih. Probabilitas pada Decision Tree adalah proporsi kelas "
        "data latih di ujung cabang yang sama, sehingga nilai 100% <b>bukan</b> berarti pasti. Model "
        "dilatih pada data terbatas (320 baris) dan dapat salah.<br><br>" + DISCLAIMER + "</div>",
        unsafe_allow_html=True)


def result_card(label, p_ckd, p_not):
    kind = "ckd" if label == "CKD" else "not"
    st.markdown(
        f"<div class='result {kind}'><small>Hasil prediksi model</small><h2>{label}</h2>"
        f"<div class='row'><span>Probabilitas CKD</span><span>{p_ckd:.1%}</span></div>"
        f"<div class='bar'><div style='width:{p_ckd * 100:.1f}%'></div></div>"
        f"<div class='row'><span>Probabilitas Not CKD</span><span>{p_not:.1%}</span></div>"
        f"<div class='bar'><div style='width:{p_not * 100:.1f}%'></div></div></div>",
        unsafe_allow_html=True)


def feature_card(icon, title, text):
    return (f"<div class='feature'><div class='ico'>{icon}</div><b>{title}</b><p>{text}</p></div>")


def page_home():
    hero("CKD Prediction",
         "Demonstrasi klasifikasi Chronic Kidney Disease (penyakit ginjal kronis) dengan "
         "Decision Tree Classifier, sebuah metode supervised learning.",
         ["Decision Tree", "Binary classification", "24 variabel input", "Proyek akademik"])
    notice()
    a, b, c = st.columns(3)
    a.markdown(feature_card("✍️", "Input manual", "Isi 24 variabel pemeriksaan lewat formulir, lalu lihat hasil dan probabilitas."), unsafe_allow_html=True)
    b.markdown(feature_card("📄", "Unggah CSV", "Prediksi banyak baris sekaligus, dengan validasi kolom dan unduhan hasil."), unsafe_allow_html=True)
    c.markdown(feature_card("📊", "Transparan", "Parameter model, metrik, dan confusion matrix ditampilkan apa adanya."), unsafe_allow_html=True)

    _, metadata, problem = try_artifacts()
    section("Ringkasan dataset")
    cols = st.columns(4)
    cols[0].metric("Jumlah data", "400")
    cols[1].metric("Variabel asli", "24")
    cols[2].metric("Fitur setelah encoding", "34")
    cols[3].metric("Training / testing", "320 / 80")
    st.caption("Target 'class': 1 = CKD (250 data), 0 = Not CKD (150 data).")
    section("Metrik evaluasi eksperimen")
    show_metrics(metadata["metrics"] if metadata else core.NOTEBOOK_RESULT)
    if problem:
        st.error(f"Model belum siap digunakan. {problem}")
        st.caption("Angka di atas berasal dari notebook eksperimen.")


GROUPS_NUM = [
    ("Data umum", ["age", "bp"]),
    ("Pemeriksaan urine", ["sg", "al", "su"]),
    ("Kimia darah", ["bgr", "bu", "sc", "sod", "pot"]),
    ("Hematologi", ["hemo", "pcv", "wbcc", "rbcc"]),
]
GROUPS_CAT = [
    ("Mikroskopis urine", ["rbc", "pc", "pcc", "ba"]),
    ("Riwayat dan gejala", ["htn", "dm", "cad", "appet", "pe", "ane"]),
]


def render_manual(model, metadata):
    version = st.session_state.setdefault("form_version", 0)
    values = {}

    def field(col, target):
        if col in core.NUMERIC:
            label, unit, low, high, integer, _ = core.NUMERIC[col]
            values[col] = target.number_input(
                f"{label} ({unit})", value=None, step=1.0 if integer else 0.005 if col == "sg" else 0.1,
                format="%g", placeholder="Belum diisi", key=f"{col}_{version}",
                help=f"Kolom dataset: {col}. Batas input {low:g} - {high:g}.")
        else:
            label, cats = core.CATEGORICAL[col]
            values[col] = target.selectbox(label, cats, index=None, placeholder="Pilih...",
                                           key=f"{col}_{version}", help=f"Kolom dataset: {col}.")
        target.markdown(f"<span class='code'>{col}</span>", unsafe_allow_html=True)

    importances = getattr(model, "feature_importances_", None)
    used = {name.split("_")[0] for name, imp in zip(core.FEATURE_COLUMNS, importances) if imp > 0} \
        if importances is not None else set(core.RAW_COLUMNS)
    main_cols = [c for c in core.RAW_COLUMNS if c in used]
    extra_cols = [c for c in core.RAW_COLUMNS if c not in used]

    section("Formulir data", f"{len(main_cols)} isian utama wajib diisi. Isian tambahan boleh dikosongkan. Gunakan data tanpa identitas pribadi. Aplikasi tidak menyimpan isian.")
    with st.container(border=True):
        st.markdown(f"<div class='grp'>Isian utama ({len(main_cols)}) - dipakai oleh pohon keputusan</div>",
                    unsafe_allow_html=True)
        grid = st.columns(4)
        for i, col in enumerate(main_cols):
            field(col, grid[i % 4])
    with st.expander(f"Isian tambahan ({len(extra_cols)}) - opsional, tidak memengaruhi hasil model ini",
                     expanded=False):
        st.caption("Variabel ini ada di dataset dan skema training, tetapi tidak dipakai oleh pohon pada model "
                   "yang sekarang, sehingga boleh dikosongkan. Isian yang kosong diisi median/modus data eksperimen "
                   "(ditampilkan di bawah) hanya agar bentuk input sesuai skema training. Hasil prediksi tidak berubah.")
        for title, cols_ in GROUPS_NUM + GROUPS_CAT:
            sub = [c for c in cols_ if c in extra_cols]
            if not sub:
                continue
            st.markdown(f"<div class='grp'>{title}</div>", unsafe_allow_html=True)
            grid = st.columns(4 if len(sub) == 4 else 3)
            for i, col in enumerate(sub):
                field(col, grid[i % len(grid)])

    empty = [c for c in main_cols if values[c] is None]
    skipped = [c for c in extra_cols if values[c] is None]
    problems = []
    for col in core.RAW_COLUMNS:
        if values[col] is not None:
            try:
                (core.check_numeric if col in core.NUMERIC else core.check_categorical)(col, values[col])
            except core.InputError as exc:
                problems.extend(exc.messages)
    if problems:
        show_errors(problems)

    filled_main = len(main_cols) - len(empty)
    section("Ringkasan input")
    st.progress(filled_main / len(main_cols), text=f"{filled_main} dari {len(main_cols)} isian utama terisi")
    if empty:
        st.caption(f"Isian utama yang belum diisi: {', '.join(empty)}.")
    if skipped:
        st.caption(f"{len(skipped)} isian tambahan dikosongkan: akan diisi median/modus data eksperimen "
                   f"({', '.join(skipped)}). Tidak memengaruhi hasil model ini.")
    with st.expander("Lihat tabel ringkasan", expanded=False):
        st.dataframe(pd.DataFrame({
            "Variabel": core.RAW_COLUMNS,
            "Keterangan": [(core.NUMERIC.get(c) or core.CATEGORICAL[c])[0] for c in core.RAW_COLUMNS],
            "Nilai": ["(kosong, diisi otomatis)" if values[c] is None and c in extra_cols
                      else "(kosong)" if values[c] is None else
                      f"{values[c]:g}" if c in core.NUMERIC else values[c] for c in core.RAW_COLUMNS],
        }), hide_index=True)

    outside = [c for c, spec in core.NUMERIC.items()
               if values[c] is not None and not spec[5][0] <= values[c] <= spec[5][1]]
    if outside:
        st.warning(f"Nilai {', '.join(outside)} berada di luar rentang dataset eksperimen, "
                   "sehingga hasil model lebih tidak dapat diandalkan.")

    ready = not empty and not problems
    snapshot = tuple(values[c] for c in core.RAW_COLUMNS)
    left, right, _ = st.columns([1, 1, 3])
    pressed = left.button("Prediksi", type="primary", disabled=not ready)
    if right.button("Kosongkan"):
        st.session_state["form_version"] = version + 1
        st.session_state.pop("predicted_for", None)
        st.rerun()
    if pressed:
        st.session_state["predicted_for"] = snapshot
    if ready and st.session_state.get("predicted_for") == snapshot:
        raw, _ = core.validate_records([values], metadata["imputation"] if skipped else None)
        result = core.predict(model, core.encode(raw)).iloc[0]
        result_card(result["Prediksi"], result["Probabilitas CKD"], result["Probabilitas Not CKD"])
        explain_results()


def render_csv(model, metadata):
    section("Unggah file CSV", "Pemisah koma, desimal titik. Urutan kolom bebas, akan disusun ulang sesuai training.")
    with st.container(border=True):
        st.markdown(
            "Dua format diterima:\n"
            "1. **24 variabel asli**: " + ", ".join(f"`{c}`" for c in core.RAW_COLUMNS) + "\n"
            "2. **34 fitur hasil encoding**, seperti `ckd_prepared_data.csv`.\n\n"
            "Kolom `class` dan kolom tambahan tidak dipakai. Jangan sertakan identitas pribadi.")
        template = ",".join(core.RAW_COLUMNS) + "\n"
        st.download_button("Unduh template CSV (tanpa data)", template, "template_input.csv", "text/csv")

    upload = st.file_uploader("Pilih file CSV", type=["csv"])
    allow_impute = st.checkbox(
        "Izinkan pengisian nilai kosong dengan median/modus data eksperimen (format 24 variabel)",
        value=False)
    if upload is None:
        return
    try:
        fmt, records, header = core.read_csv_upload(upload.name, upload.getvalue())
        used = core.RAW_COLUMNS if fmt == "raw" else core.FEATURE_COLUMNS
        extra = [c for c in header if c not in used]
        if extra:
            st.warning(f"Kolom berikut tidak dipakai dan tidak disertakan di hasil: {', '.join(extra)}.")
        if fmt == "raw":
            data, filled = core.validate_records(
                records, metadata["imputation"] if allow_impute else None)
            features = core.encode(data)
        else:
            data, filled = core.validate_encoded(records), []
            features = data
    except core.InputError as exc:
        show_errors(exc.messages)
        return

    if filled:
        st.warning(f"{len(filled)} nilai kosong diisi atas persetujuan Anda.")
        with st.expander("Lihat rincian pengisian"):
            st.text("\n".join(filled))

    result = pd.concat([core.predict(model, features), data], axis=1)
    result.insert(0, "Baris", range(1, len(result) + 1))
    notes = {i: [] for i in result["Baris"]}
    for note in filled:
        row, detail = note.split(": ", 1)
        notes[int(row.split()[1])].append(detail)
    result["Catatan pengisian"] = [" ".join(notes[i]) for i in result["Baris"]]

    section("Hasil prediksi")
    left, right, total = st.columns(3)
    left.metric("Diprediksi CKD", int((result["Prediksi"] == "CKD").sum()))
    right.metric("Diprediksi Not CKD", int((result["Prediksi"] == "Not CKD").sum()))
    total.metric("Total baris", len(result))
    st.dataframe(result, hide_index=True)
    st.download_button("Unduh hasil (CSV)", result.to_csv(index=False).encode("utf-8"),
                       "hasil_prediksi_ckd.csv", "text/csv")
    explain_results()


def page_predict():
    hero("Prediksi", "Masukkan data pemeriksaan secara manual atau unggah file CSV.", small=True)
    notice()
    model, metadata, problem = try_artifacts()
    if problem:
        st.error(f"Model belum siap digunakan. {problem}")
        return
    if not metadata["matches_notebook"]:
        st.warning("Model ini hasil training yang TIDAK identik dengan eksperimen di notebook.")
    mode = st.radio("Cara memasukkan data", ["Input Manual", "Unggah CSV"], horizontal=True)
    if mode == "Input Manual":
        render_manual(model, metadata)
    else:
        render_csv(model, metadata)


def page_info():
    hero("Informasi Model", "Algoritma, parameter, dan hasil evaluasi eksperimen.", small=True)
    _, metadata, problem = try_artifacts()
    section("Algoritma dan parameter", "Decision Tree Classifier (scikit-learn)")
    st.table(pd.DataFrame({"Parameter": list(core.MODEL_PARAMS),
                           "Nilai": [str(v) for v in core.MODEL_PARAMS.values()]}))
    metrics = metadata["metrics"] if metadata else core.NOTEBOOK_RESULT
    section("Evaluasi eksperimen (data testing)")
    show_metrics(metrics)
    section("Confusion matrix")
    st.table(pd.DataFrame(metrics["confusion_matrix"],
                          index=["Aktual Not CKD", "Aktual CKD"],
                          columns=["Prediksi Not CKD", "Prediksi CKD"]))
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    st.caption(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}.")
    section("Keterbatasan")
    st.markdown(
        "- Metrik di atas **tidak** mengukur kebenaran prediksi untuk data baru yang Anda masukkan.\n"
        "- Data testing hanya 80 baris dan berasal dari dataset yang sama dengan data latih.\n"
        "- Median/modus dihitung dari seluruh 400 data sebelum pembagian, sehingga evaluasi "
        "bisa sedikit optimistis.")
    if problem:
        st.error(f"Model belum siap digunakan. {problem}")
    else:
        st.caption(f"scikit-learn {metadata['sklearn_version']}, dilatih {metadata['trained_at']}. "
                   + ("Cocok dengan hasil notebook." if metadata["matches_notebook"]
                      else "TIDAK cocok dengan hasil notebook."))


def main():
    st.set_page_config(page_title="CKD Prediction", page_icon="🩺", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    pages = {"Beranda": page_home, "Prediksi": page_predict, "Informasi Model": page_info}
    with st.sidebar:
        st.markdown("<div class='brand'><div class='logo'>🩺</div><div><b>CKD Prediction</b>"
                    "<span>Decision Tree Classifier</span></div></div>", unsafe_allow_html=True)
        choice = st.radio("Navigasi", list(pages), label_visibility="collapsed")
        st.caption("Proyek akademik. Bukan diagnosis medis.")
    try:
        pages[choice]()
    except Exception:  # detail hanya ke log server, bukan ke pengguna
        logging.exception("Kesalahan aplikasi")
        st.error("Terjadi kesalahan saat memproses. Muat ulang halaman atau periksa data Anda.")
    st.markdown("<div class='foot'>CKD Prediction · proyek Machine Learning · bukan alat diagnosis medis</div>",
                unsafe_allow_html=True)


main()
