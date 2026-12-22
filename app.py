from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

MODEL_PATH = Path("house_price_model.joblib")


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


st.title("🏠 House Price Prediction System")
st.caption("End-to-end Linear Regression pipeline with feature engineering and live predictions.")

if not MODEL_PATH.exists():
    st.error("Model file not found! Please run `python train_model.py` first.")
    st.stop()

artifact = load_artifact()
pipeline = artifact["pipeline"]
features = artifact["features"]
metrics = artifact["metrics"]
coefficients = artifact["coefficients"]

# Top KPI row
m1, m2, m3 = st.columns(3)
m1.metric("Model R² Score", f"{metrics['r2']:.3f}")
m2.metric("Mean Absolute Error", f"${metrics['mae_usd']:,.0f}")
m3.metric("Root Mean Squared Error", f"${metrics['rmse_usd']:,.0f}")

st.divider()

col_input, col_output = st.columns([1.2, 1], gap="large")

with col_input:
    st.subheader("Property & Neighborhood Features")
    c1, c2 = st.columns(2)
    with c1:
        med_inc = st.slider("Median Income ($10k units)", 0.5, 15.0, 4.5, 0.1)
        house_age = st.slider("House Age (years)", 1, 52, 25)
        ave_rooms = st.slider("Average Rooms", 1.0, 12.0, 5.5, 0.1)
        ave_bedrms = st.slider("Average Bedrooms", 0.5, 4.5, 1.1, 0.1)
    with c2:
        population = st.number_input("Block Population", 50, 10000, 1200, step=50)
        ave_occup = st.slider("Average Occupancy", 1.0, 6.0, 2.8, 0.1)
        latitude = st.number_input("Latitude", 32.5, 42.0, 34.05, format="%.2f")
        longitude = st.number_input("Longitude", -124.5, -114.0, -118.25, format="%.2f")

    predict_btn = st.button("Predict House Price", type="primary", use_container_width=True)

with col_output:
    st.subheader("Prediction Result")
    bedrooms_per_room = ave_bedrms / ave_rooms
    rooms_per_person = ave_rooms / ave_occup

    input_df = pd.DataFrame(
        [
            {
                "MedInc": med_inc,
                "HouseAge": house_age,
                "AveRooms": ave_rooms,
                "AveBedrms": ave_bedrms,
                "Population": population,
                "AveOccup": ave_occup,
                "Latitude": latitude,
                "Longitude": longitude,
                "BedroomsPerRoom": bedrooms_per_room,
                "RoomsPerPerson": rooms_per_person,
            }
        ]
    )[features]

    pred_usd = max(0.0, float(pipeline.predict(input_df)[0]) * 100_000)

    if predict_btn:
        st.success("Prediction updated!")

    st.metric("Estimated Market Value", f"${pred_usd:,.0f}")
    st.caption(
        f"Derived ratios — Bedrooms/Room: `{bedrooms_per_room:.2f}` | Rooms/Person: `{rooms_per_person:.2f}`"
    )

    st.subheader("Feature Impact (Standardized Weights)")
    coef_df = (
        pd.DataFrame.from_dict(coefficients, orient="index", columns=["Weight"])
        .sort_values("Weight", ascending=False)
    )
    st.bar_chart(coef_df)