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

# Custom dark glassmorphic styling
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, #111827 0%, #090D16 55%, #05070C 100%);
            color: #F3F4F6;
        }
        .hero-box {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.16), rgba(139, 92, 246, 0.12));
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 16px;
            padding: 1.5rem 1.8rem;
            margin-bottom: 1.2rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            background: linear-gradient(90deg, #FFFFFF, #93C5FD, #C4B5FD);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-sub {
            color: #9CA3AF;
            margin-top: 0.35rem;
            font-size: 0.96rem;
        }
        .val-card {
            background: linear-gradient(145deg, #111827, #0F172A);
            border: 1px solid rgba(96, 165, 250, 0.35);
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
            margin-bottom: 1rem;
        }
        .val-label {
            color: #93C5FD;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 600;
        }
        .val-price {
            font-size: 2.6rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0.25rem 0;
            line-height: 1.15;
        }
        .val-range {
            color: #9CA3AF;
            font-size: 0.92rem;
            margin-bottom: 0.9rem;
        }
        .badge {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            border: 1px solid rgba(255, 255, 255, 0.15);
        }
        .kpi-card {
            background: rgba(17, 24, 39, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 1rem 1.2rem;
        }
        .kpi-title {
            color: #9CA3AF;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .kpi-val {
            color: #F9FAFB;
            font-size: 1.5rem;
            font-weight: 700;
            margin-top: 0.2rem;
        }
        .bar-row {
            margin-bottom: 0.75rem;
        }
        .bar-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            margin-bottom: 0.25rem;
            color: #E5E7EB;
        }
        .bar-track {
            width: 100%;
            height: 9px;
            background: rgba(148, 163, 184, 0.15);
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill-pos {
            height: 100%;
            background: linear-gradient(90deg, #3B82F6, #22D3EE);
            border-radius: 999px;
        }
        .bar-fill-neg {
            height: 100%;
            background: linear-gradient(90deg, #F43F5E, #FB7185);
            border-radius: 999px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = Path("house_price_model.joblib")
USD_TO_INR = 85.0

CITY_PRESETS = {
    "Custom Location": None,
    "Los Angeles": (34.05, -118.25, 5.2),
    "San Francisco": (37.77, -122.42, 8.5),
    "Silicon Valley (San Jose)": (37.33, -121.89, 9.2),
    "San Diego": (32.72, -117.16, 6.0),
    "Sacramento": (38.58, -121.49, 4.3),
    "Fresno": (36.74, -119.79, 3.1),
}

FEATURE_LABELS = {
    "MedInc": "Median Income",
    "HouseAge": "House Age",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Block Population",
    "AveOccup": "Average Occupancy",
    "Latitude": "Latitude (North-South)",
    "Longitude": "Longitude (East-West)",
    "BedroomsPerRoom": "Bedrooms / Room Ratio",
    "RoomsPerPerson": "Rooms / Person Ratio",
}


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


def format_currency(usd_value: float, currency: str) -> str:
    if currency == "INR (₹)":
        inr = usd_value * USD_TO_INR
        if inr >= 1e7:
            return f"₹{inr / 1e7:.2f} Cr"
        return f"₹{inr / 1e5:.1f} L"
    return f"${usd_value:,.0f}"


def get_segment(usd_value: float):
    if usd_value < 150_000:
        return "Affordable Segment", "#10B981", "rgba(16, 185, 129, 0.16)"
    if usd_value < 280_000:
        return "Mid-Market Segment", "#3B82F6", "rgba(59, 130, 246, 0.16)"
    if usd_value < 400_000:
        return "Premium Segment", "#A855F7", "rgba(168, 85, 247, 0.16)"
    return "Luxury Segment", "#F59E0B", "rgba(245, 158, 11, 0.16)"


def predict_price(pipeline, features, med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, lat, lon):
    bed_ratio = ave_bedrms / ave_rooms
    room_ratio = ave_rooms / ave_occup
    df = pd.DataFrame(
        [
            {
                "MedInc": med_inc,
                "HouseAge": house_age,
                "AveRooms": ave_rooms,
                "AveBedrms": ave_bedrms,
                "Population": population,
                "AveOccup": ave_occup,
                "Latitude": lat,
                "Longitude": lon,
                "BedroomsPerRoom": bed_ratio,
                "RoomsPerPerson": room_ratio,
            }
        ]
    )[features]
    pred_usd = max(25_000.0, float(pipeline.predict(df)[0]) * 100_000)
    return pred_usd, bed_ratio, room_ratio


if not MODEL_PATH.exists():
    st.error("Model file `house_price_model.joblib` not found. Run `python train_model.py` first.")
    st.stop()

artifact = load_artifact()
pipeline = artifact["pipeline"]
features = artifact["features"]
metrics = artifact["metrics"]
coefficients = artifact["coefficients"]

# Initialize session state for city presets
if "lat" not in st.session_state:
    st.session_state.lat = 34.05
if "lon" not in st.session_state:
    st.session_state.lon = -118.25
if "med_inc" not in st.session_state:
    st.session_state.med_inc = 5.2


def apply_city_preset():
    preset = CITY_PRESETS.get(st.session_state.selected_city)
    if preset:
        st.session_state.lat, st.session_state.lon, st.session_state.med_inc = preset


# Header banner
h_left, h_right = st.columns([3.5, 1])
with h_left:
    st.markdown(
        """
        <div class="hero-box">
            <p class="hero-title">🏠 PropVal AI — House Price Prediction System</p>
            <p class="hero-sub">End-to-end Linear Regression valuation engine with engineered layout ratios, geospatial presets, and live inference.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h_right:
    st.write("")
    currency = st.radio(
        "Display Currency",
        ["USD ($)", "INR (₹)"],
        horizontal=True,
    )

# Top KPI Strip
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">Model R² Score</div><div class="kpi-val">{metrics["r2"]:.3f}</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">Mean Absolute Error</div><div class="kpi-val">{format_currency(metrics["mae_usd"], currency)}</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">RMSE</div><div class="kpi-val">{format_currency(metrics["rmse_usd"], currency)}</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-title">Active Features</div><div class="kpi-val">{len(features)} Signals</div></div>',
        unsafe_allow_html=True,
    )

st.write("")

# 3-Tab Dashboard
tab_est, tab_cmp, tab_ana = st.tabs(
    ["🏠 Price Estimator", "⚖️ Compare Properties", "📊 Model Analytics"]
)

# ==================== TAB 1: PRICE ESTIMATOR ====================
with tab_est:
    col_in, col_out = st.columns([1.25, 1], gap="large")

    with col_in:
        st.subheader("Configure Property & Location")
        st.selectbox(
            "Quick City Preset (auto-fills coordinates & typical income)",
            list(CITY_PRESETS.keys()),
            index=1,
            key="selected_city",
            on_change=apply_city_preset,
        )

        c1, c2 = st.columns(2)
        with c1:
            med_inc = st.slider(
                "Median Income ($10k units)", 0.5, 15.0, step=0.1, key="med_inc"
            )
            house_age = st.slider("House Age (years)", 1, 52, 22)
            ave_rooms = st.slider("Average Rooms", 1.0, 12.0, 5.8, 0.1)
            ave_bedrms = st.slider("Average Bedrooms", 0.5, 4.5, 1.1, 0.1)
        with c2:
            population = st.number_input("Block Population", 50, 10000, 1400, step=50)
            ave_occup = st.slider("Average Occupancy", 1.0, 6.0, 2.7, 0.1)
            latitude = st.number_input("Latitude", 32.5, 42.0, format="%.2f", key="lat")
            longitude = st.number_input("Longitude", -124.5, -114.0, format="%.2f", key="lon")

        st.caption("Selected Location Preview")
        st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), zoom=7)

    with col_out:
        st.subheader("Live Valuation")
        pred_usd, bed_ratio, room_ratio = predict_price(
            pipeline,
            features,
            med_inc,
            house_age,
            ave_rooms,
            ave_bedrms,
            population,
            ave_occup,
            latitude,
            longitude,
        )

        low_usd = max(25_000.0, pred_usd - metrics["mae_usd"])
        high_usd = pred_usd + metrics["mae_usd"]
        seg_label, seg_color, seg_bg = get_segment(pred_usd)

        st.markdown(
            f"""
            <div class="val-card">
                <div class="val-label">Estimated Market Value</div>
                <div class="val-price">{format_currency(pred_usd, currency)}</div>
                <div class="val-range">Expected Range (± MAE): {format_currency(low_usd, currency)} – {format_currency(high_usd, currency)}</div>
                <span class="badge" style="color:{seg_color}; background:{seg_bg}; border-color:{seg_color};">
                    ● {seg_label}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r1, r2 = st.columns(2)
        r1.metric("Bedrooms / Room", f"{bed_ratio:.2f}", help="Engineered layout density ratio")
        r2.metric("Rooms / Person", f"{room_ratio:.2f}", help="Engineered living space ratio")

        st.markdown("##### Property Snapshot")
        summary_df = pd.DataFrame(
            {
                "Parameter": ["City Preset", "Median Income", "House Age", "Rooms / Bedrooms", "Coordinates"],
                "Value": [
                    st.session_state.selected_city,
                    f"${med_inc * 10_000:,.0f} / yr",
                    f"{house_age} yrs",
                    f"{ave_rooms:.1f} rooms / {ave_bedrms:.1f} beds",
                    f"{latitude:.2f}, {longitude:.2f}",
                ],
            }
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        report_text = f"""PROPVAL AI — HOUSE PRICE VALUATION REPORT
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}
--------------------------------------------------
City Preset      : {st.session_state.selected_city}
Coordinates      : {latitude:.2f}, {longitude:.2f}
Median Income    : ${med_inc * 10_000:,.0f} / year
House Age        : {house_age} years
Average Rooms    : {ave_rooms:.1f}
Average Bedrooms : {ave_bedrms:.1f}
Block Population : {population}
Average Occupancy: {ave_occup:.1f}
--------------------------------------------------
Engineered Features:
- Bedrooms/Room  : {bed_ratio:.2f}
- Rooms/Person   : {room_ratio:.2f}
--------------------------------------------------
Estimated Value  : {format_currency(pred_usd, currency)}
Expected Range   : {format_currency(low_usd, currency)} - {format_currency(high_usd, currency)}
Market Segment   : {seg_label}
Model R² Score   : {metrics['r2']:.3f}
"""
        st.download_button(
            "⬇️ Download Valuation Report (.txt)",
            data=report_text,
            file_name="house_valuation_report.txt",
            mime="text/plain",
            use_container_width=True,
            type="primary",
        )

# ==================== TAB 2: COMPARE PROPERTIES ====================
with tab_cmp:
    st.subheader("Side-by-Side Property Comparison")
    st.caption("Compare two properties across different cities, incomes, or layouts to see the valuation difference.")

    ca, cb = st.columns(2, gap="large")
    city_options = [c for c in CITY_PRESETS.keys() if c != "Custom Location"]

    with ca:
        st.markdown("#### 🔵 Property A")
        city_a = st.selectbox("City (A)", city_options, index=0, key="city_a")
        lat_a, lon_a, def_inc_a = CITY_PRESETS[city_a]
        inc_a = st.slider("Median Income A ($10k)", 0.5, 15.0, def_inc_a, 0.1, key="inc_a")
        age_a = st.slider("House Age A (yrs)", 1, 52, 20, key="age_a")
        rooms_a = st.slider("Avg Rooms A", 1.0, 12.0, 5.5, 0.1, key="rooms_a")
        beds_a = st.slider("Avg Bedrooms A", 0.5, 4.5, 1.1, 0.1, key="beds_a")
        price_a, _, _ = predict_price(pipeline, features, inc_a, age_a, rooms_a, beds_a, 1200, 2.8, lat_a, lon_a)
        st.metric("Property A Valuation", format_currency(price_a, currency))

    with cb:
        st.markdown("#### 🟣 Property B")
        city_b = st.selectbox("City (B)", city_options, index=1, key="city_b")
        lat_b, lon_b, def_inc_b = CITY_PRESETS[city_b]
        inc_b = st.slider("Median Income B ($10k)", 0.5, 15.0, def_inc_b, 0.1, key="inc_b")
        age_b = st.slider("House Age B (yrs)", 1, 52, 15, key="age_b")
        rooms_b = st.slider("Avg Rooms B", 1.0, 12.0, 6.5, 0.1, key="rooms_b")
        beds_b = st.slider("Avg Bedrooms B", 0.5, 4.5, 1.3, 0.1, key="beds_b")
        price_b, _, _ = predict_price(pipeline, features, inc_b, age_b, rooms_b, beds_b, 1200, 2.8, lat_b, lon_b)
        diff = price_b - price_a
        diff_prefix = "+" if diff >= 0 else "-"
        st.metric(
            "Property B Valuation",
            format_currency(price_b, currency),
            delta=f"{diff_prefix}{format_currency(abs(diff), currency)} vs A",
        )

    st.divider()
    cmp_df = pd.DataFrame(
        {
            "Metric": ["City", "Median Income", "House Age", "Rooms / Bedrooms", "Estimated Value"],
            "Property A": [city_a, f"${inc_a * 10_000:,.0f}", f"{age_a} yrs", f"{rooms_a:.1f} / {beds_a:.1f}", format_currency(price_a, currency)],
            "Property B": [city_b, f"${inc_b * 10_000:,.0f}", f"{age_b} yrs", f"{rooms_b:.1f} / {beds_b:.1f}", format_currency(price_b, currency)],
        }
    )
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

# ==================== TAB 3: MODEL ANALYTICS ====================
with tab_ana:
    st.subheader("Standardized Feature Impact")
    st.caption("Blue bars increase predicted house value; coral bars pull predicted value down (standardized Linear Regression weights).")

    sorted_coefs = sorted(coefficients.items(), key=lambda x: abs(x[1]), reverse=True)
    max_abs = max(abs(v) for _, v in sorted_coefs) or 1.0

    a_left, a_right = st.columns([1.4, 1], gap="large")
    with a_left:
        for feat, val in sorted_coefs:
            pct = min(100.0, (abs(val) / max_abs) * 100.0)
            bar_cls = "bar-fill-pos" if val >= 0 else "bar-fill-neg"
            sign = "+" if val >= 0 else ""
            label = FEATURE_LABELS.get(feat, feat)
            st.markdown(
                f"""
                <div class="bar-row">
                    <div class="bar-meta">
                        <span>{label}</span>
                        <span><strong>{sign}{val:.3f}</strong></span>
                    </div>
                    <div class="bar-track">
                        <div class="{bar_cls}" style="width:{pct:.1f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with a_right:
        st.markdown("##### Pipeline Architecture")
        st.info(
            """
            1. **Data Cleaning:** Removed missing values, artificial `$500k` cap ceiling records, and extreme room/occupancy outliers.
            2. **Feature Engineering:** Added `BedroomsPerRoom` and `RoomsPerPerson` ratios to capture layout efficiency.
            3. **Scaling + Model:** `StandardScaler` + `LinearRegression` inside a Scikit-learn `Pipeline` (80/20 train-test split).
            4. **Serialization:** Exported as `house_price_model.joblib` with evaluation metrics and standardized weights.
            """
        )
        if currency == "INR (₹)":
            st.caption("INR values are converted at an illustrative rate of ₹85 per USD for Indian market readability.")
