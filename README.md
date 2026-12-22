# 🏠 PropVal AI — House Price Prediction System

An end-to-end Machine Learning web application that predicts house prices from property and neighborhood features using a scaled **Linear Regression** pipeline and an interactive **Streamlit** dashboard.

## 🔗 Live Demo
- **Live App:** https://house-price-prediction-shivaniiii.streamlit.app

## 📊 Model Performance
| Metric | USD ($) | INR (₹ approx.) |
| :--- | :--- | :--- |
| **R² Score** | `0.657` | `0.657` |
| **Mean Absolute Error (MAE)** | `$42,270` | `₹35.9 L` |
| **Root Mean Squared Error (RMSE)** | `$57,812` | `₹49.1 L` |

## ✨ Key Features
- **Quick City Presets & Live Map:** One-click presets (Los Angeles, San Francisco, Silicon Valley, San Diego, Sacramento, Fresno) with automatic coordinates and map preview.
- **Live Valuation Engine:** Real-time market value prediction with expected `± MAE` price range, market segment badge (*Affordable / Mid-Market / Premium / Luxury*), and **USD ($) ↔ INR (₹)** currency toggle.
- **Side-by-Side Comparison:** Dedicated tab to compare two properties across cities, incomes, and layouts with live valuation delta.
- **Model Analytics & Export:** Standardized feature-impact visualization, pipeline architecture summary, and downloadable `.txt` valuation report.

## 🧠 ML Pipeline
1. **Data Cleaning:** Loaded the California Housing dataset, removed missing values, filtered capped `$500k` ceiling records and extreme room/occupancy outliers.
2. **Feature Engineering:** Created `BedroomsPerRoom` and `RoomsPerPerson` layout ratios (10 active signals total).
3. **Training & Serialization:** Built a Scikit-learn `Pipeline` (`StandardScaler` + `LinearRegression`) on an 80/20 train-test split and serialized the artifact with `joblib`.

## 🛠️ Tech Stack
Python • Pandas • NumPy • Scikit-learn • Joblib • Streamlit • Google Colab • GitHub

## 📂 Repository Structure
- `train_model.py` — Data cleaning, EDA, feature engineering, model training, evaluation, and model export
- `app.py` — Interactive 3-tab Streamlit dashboard (`PropVal AI`)
- `house_price_model.joblib` — Trained Linear Regression pipeline, metrics, and standardized coefficients
- `requirements.txt` — Python dependencies

## ▶️ Run Locally
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
