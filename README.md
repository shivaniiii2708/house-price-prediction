# 🏠 House Price Prediction System

An end-to-end Machine Learning web application that predicts house prices from property and neighborhood features using a scaled **Linear Regression** pipeline and **Streamlit**.

## 🔗 Live Demo
- **Live App:** https://house-price-prediction-shivaniiii.streamlit.app

## 📊 Model Performance
| Metric | Value |
| :--- | :--- |
| **R² Score** | `0.657` |
| **Mean Absolute Error (MAE)** | `$42,270` |
| **Root Mean Squared Error (RMSE)** | `$57,812` |

## 📌 Project Overview
- **Data Cleaning & EDA:** Loaded the California Housing dataset, removed missing values, filtered out capped `$500k` ceiling records and extreme room/occupancy outliers, and analyzed feature correlations with house prices.
- **Feature Engineering:** Engineered domain-specific ratio features (`BedroomsPerRoom` and `RoomsPerPerson`) to capture property layout signals.
- **Model Training & Serialization:** Built a Scikit-learn `Pipeline` (`StandardScaler` + `LinearRegression`), evaluated performance on an 80/20 train-test split, and saved the trained bundle using `joblib`.
- **Interactive Web App:** Built and deployed a Streamlit interface supporting real-time inference and standardized feature-weight visualization.

## 🛠️ Tech Stack
Python • Pandas • NumPy • Scikit-learn • Joblib • Streamlit • Google Colab • GitHub

## 📂 Repository Structure
- `train_model.py` — Data cleaning, feature engineering, model training, evaluation, and model export
- `app.py` — Interactive Streamlit web interface
- `house_price_model.joblib` — Serialized Linear Regression pipeline, metrics, and feature weights
- `requirements.txt` — Project dependencies

## ▶️ Run Locally
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
