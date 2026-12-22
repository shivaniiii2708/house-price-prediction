import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_and_clean_data() -> pd.DataFrame:
    raw = fetch_california_housing(as_frame=True)
    df = raw.frame.copy()

    # Drop missing values
    df = df.dropna()

    # Remove capped $500k outliers and extreme values
    df = df[
        (df["MedHouseVal"] < 5.0)
        & (df["AveRooms"] <= 15)
        & (df["AveBedrms"] <= 5)
        & (df["AveOccup"] <= 10)
    ].copy()

    # Feature engineering
    df["BedroomsPerRoom"] = df["AveBedrms"] / df["AveRooms"]
    df["RoomsPerPerson"] = df["AveRooms"] / df["AveOccup"]
    return df


def main():
    df = load_and_clean_data()
    print(f"Cleaned dataset shape: {df.shape}")

    features = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
        "BedroomsPerRoom",
        "RoomsPerPerson",
    ]
    target = "MedHouseVal"

    # Correlation with house price
    corr = df[features + [target]].corr()[target].drop(target).sort_values(ascending=False)
    print("\nFeature Correlations with Price:")
    print(corr.round(3))

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    # Evaluate model (target unit is $100,000)
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae_usd = mean_absolute_error(y_test, y_pred) * 100_000
    rmse_usd = np.sqrt(mean_squared_error(y_test, y_pred)) * 100_000

    print("\nEvaluation Metrics:")
    print(f"  R2 Score : {r2:.4f}")
    print(f"  MAE      : ${mae_usd:,.0f}")
    print(f"  RMSE     : ${rmse_usd:,.0f}")

    coefs = pipeline.named_steps["regressor"].coef_
    coef_dict = {feat: float(val) for feat, val in zip(features, coefs)}

    artifact = {
        "pipeline": pipeline,
        "features": features,
        "metrics": {
            "r2": float(r2),
            "mae_usd": float(mae_usd),
            "rmse_usd": float(rmse_usd),
        },
        "coefficients": coef_dict,
    }
    joblib.dump(artifact, "house_price_model.joblib")
    print("\nModel saved successfully to house_price_model.joblib")


if __name__ == "__main__":
    main()