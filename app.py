from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="PropVal AI | House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean modern light-theme styling
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 45%, #F8FAFC 100%);
            color: #0F172A;
        }
        .hero-box {
            background: linear-gradient(135deg, #EFF6FF 0%, #F5F3FF 100%);
            border: 1px solid #DBEAFE;
            border-radius: 16px;
            padding: 1.5rem 1.8rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 16px rgba(37, 99, 235, 0.06);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            color: #1E3A8A;
        }
        .hero-sub {
            color: #475569;
            margin-top: 0.35rem;
            font-size: 0.96rem;
        }
        .val-card {
            background: #FFFFFF;
            border: 1.5px solid #BFDBFE;
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.07);
            margin-bottom: 1rem;
        }
        .val-label {
            color: #2563EB;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
        }
        .val-price {
            font-size: 2.6rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0.25rem 0;
            line-height: 1.15;
        }
        .val-range {
            color: #64748B;
            font-size: 0.92rem;
            margin-bottom: 0.9rem;
        }
        .badge {
            display: inline-block;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            border: 1px solid transparent;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .kpi-title {
            color: #64748B;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 600;
        }
        .kpi-val {
            color: #0F172A;
            font-size: 1.5rem;
            font-weight: 800;
            margin-top: 0.2rem;
        }
        .bar-row {
            margin-bottom: 0.8rem;
        }
        .bar-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            margin-bottom: 0.25rem;
            color: #1E293B;
        }
        .bar-track {
            width: 100%;
            height: 9px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill-pos {
            height: 100%;
            background: linear-gradient(90deg, #2563EB, #0EA5E9);
            border-radius: 999px
