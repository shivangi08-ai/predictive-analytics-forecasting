"""
Predictive Analytics Using Historical Data
============================================
Forecasts future trends using regression and time-series models.

Pipeline:
1. Generate/load historical dataset
2. Clean and preprocess data
3. Train regression model (Linear Regression) and time-series model (ARIMA)
4. Evaluate accuracy (MAE, RMSE, R2)
5. Visualize actual vs predicted, and future forecast
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")


# -------------------------------------------------
# 1. Load / Generate Historical Data
# -------------------------------------------------
def load_data(path=None):
    """
    Load historical data from CSV (must have 'date' and 'value' columns).
    If no path provided, generate synthetic sales-like data with
    trend + seasonality + noise for demonstration.
    """
    if path:
        df = pd.read_csv(path, parse_dates=["date"])
    else:
        dates = pd.date_range(start="2020-01-01", periods=48, freq="MS")
        trend = np.linspace(100, 200, len(dates))
        seasonality = 15 * np.sin(2 * np.pi * dates.month / 12)
        noise = np.random.normal(0, 5, len(dates))
        values = trend + seasonality + noise
        df = pd.DataFrame({"date": dates, "value": values})
    return df


# -------------------------------------------------
# 2. Clean & Preprocess
# -------------------------------------------------
def preprocess(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle missing values via interpolation
    df["value"] = df["value"].interpolate(method="linear")
    df = df.dropna()

    # Remove duplicates
    df = df.drop_duplicates(subset="date")

    # Feature engineering for regression
    df["time_index"] = np.arange(len(df))
    df["month"] = df["date"].dt.month

    return df


# -------------------------------------------------
# 3a. Regression Model (trend + seasonality)
# -------------------------------------------------
def train_regression(df):
    X = df[["time_index", "month"]]
    y = df["value"]

    # Polynomial features to capture non-linear trend
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_poly, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred),
    }

    return model, poly, metrics, (X_test, y_test, y_pred)


def forecast_regression(model, poly, df, periods=12):
    last_idx = df["time_index"].iloc[-1]
    last_date = df["date"].iloc[-1]

    future_idx = np.arange(last_idx + 1, last_idx + 1 + periods)
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1), periods=periods, freq="MS"
    )
    future_months = future_dates.month

    X_future = pd.DataFrame({"time_index": future_idx, "month": future_months})
    X_future_poly = poly.transform(X_future)
    preds = model.predict(X_future_poly)

    return pd.DataFrame({"date": future_dates, "forecast": preds})


# -------------------------------------------------
# 3b. Time-Series Model (Holt's Linear Exponential Smoothing)
# -------------------------------------------------
def train_holt(df, alpha=0.4, beta=0.2):
    """
    Holt's linear (double exponential smoothing) model.
    Captures level + trend without external dependencies.
    """
    series = df["value"].values
    n = len(series)

    level = series[0]
    trend = series[1] - series[0]

    fitted = np.zeros(n)
    fitted[0] = level

    residuals = []
    for t in range(1, n):
        forecast_t = level + trend
        fitted[t] = forecast_t
        residuals.append(series[t] - forecast_t)

        prev_level = level
        level = alpha * series[t] + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend

    resid_std = np.std(residuals) if residuals else 0.0

    return {
        "level": level,
        "trend": trend,
        "resid_std": resid_std,
        "fitted": fitted,
    }


def forecast_holt(holt_model, periods=12, last_date=None):
    level = holt_model["level"]
    trend = holt_model["trend"]
    resid_std = holt_model["resid_std"]

    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1), periods=periods, freq="MS"
    )

    forecasts = np.array([level + (h + 1) * trend for h in range(periods)])
    ci_width = 1.96 * resid_std * np.sqrt(np.arange(1, periods + 1))

    return pd.DataFrame({
        "date": future_dates,
        "forecast": forecasts,
        "lower_ci": forecasts - ci_width,
        "upper_ci": forecasts + ci_width,
    })


# -------------------------------------------------
# 4. Visualization
# -------------------------------------------------
def plot_results(df, reg_test_data, reg_future, holt_future, out_path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    # --- Plot 1: Regression actual vs predicted (test set) ---
    X_test, y_test, y_pred = reg_test_data
    test_dates = df["date"].iloc[-len(y_test):]

    axes[0].plot(df["date"], df["value"], label="Historical Data", color="steelblue")
    axes[0].plot(test_dates, y_pred, "o--", label="Regression Predicted (Test)", color="orange")
    axes[0].plot(reg_future["date"], reg_future["forecast"], "s--",
                  label="Regression Forecast (Future)", color="green")
    axes[0].set_title("Regression Model: Historical Data vs Predictions/Forecast")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Value")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # --- Plot 2: Holt's Linear Smoothing forecast with confidence interval ---
    axes[1].plot(df["date"], df["value"], label="Historical Data", color="steelblue")
    axes[1].plot(holt_future["date"], holt_future["forecast"], "o--",
                  label="Holt Linear Forecast", color="crimson")
    axes[1].fill_between(
        holt_future["date"], holt_future["lower_ci"], holt_future["upper_ci"],
        color="crimson", alpha=0.2, label="95% Confidence Interval"
    )
    axes[1].set_title("Time-Series Model (Holt's Linear Smoothing): Future Trend Forecast")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Value")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# -------------------------------------------------
# Main Pipeline
# -------------------------------------------------
def main(csv_path=None, forecast_periods=12,
         output_plot="/mnt/user-data/outputs/forecast_results.png",
         output_csv="/mnt/user-data/outputs/forecast_output.csv"):

    print("Step 1: Loading data...")
    df_raw = load_data(csv_path)

    print("Step 2: Cleaning and preprocessing...")
    df = preprocess(df_raw)

    print("Step 3: Training regression model...")
    reg_model, poly, reg_metrics, reg_test_data = train_regression(df)
    reg_future = forecast_regression(reg_model, poly, df, periods=forecast_periods)

    print("Step 4: Training time-series model (Holt's Linear Smoothing)...")
    holt_model = train_holt(df)
    holt_future = forecast_holt(holt_model, periods=forecast_periods,
                                  last_date=df["date"].iloc[-1])

    print("\n--- Regression Model Evaluation ---")
    for k, v in reg_metrics.items():
        print(f"{k}: {v:.3f}")

    print("\n--- Time-Series Model (Holt) Parameters ---")
    print(f"Level: {holt_model['level']:.3f}, Trend: {holt_model['trend']:.3f}, "
          f"Residual Std: {holt_model['resid_std']:.3f}")

    print("\nStep 5: Generating visualizations...")
    plot_results(df, reg_test_data, reg_future, holt_future, output_plot)
    print(f"Plot saved to: {output_plot}")

    # Save combined forecast output
    combined = reg_future.rename(columns={"forecast": "regression_forecast"}).merge(
        holt_future[["date", "forecast", "lower_ci", "upper_ci"]].rename(
            columns={"forecast": "holt_forecast"}),
        on="date"
    )
    combined.to_csv(output_csv, index=False)
    print(f"Forecast data saved to: {output_csv}")

    return df, reg_metrics, combined


if __name__ == "__main__":
    main()
