# forecast_model.py
import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from sklearn.metrics import mean_absolute_error, mean_squared_error

class ForecastModel:
    def __init__(self, csv_path="gold_price_dataset_with_inr.csv", regressors=None):
        """
        regressors: list of column names in CSV to use as external regressors.
                    Example: ["USD_Index","Oil_Price","Inflation_Rate","Interest_Rate"]
        """
        self.csv_path = csv_path
        # Default regressors if not provided
        self.regressors = regressors or ["USD_Index", "Oil_Price", "Inflation_Rate", "Interest_Rate"]
        self.df = self._preprocess_data()
        # Ensure regressors exist in df, drop any missing regressor columns
        self.regressors = [r for r in self.regressors if r in self.df.columns]
        # Prepare data for Prophet (rename to ds & y)
        df_prophet = self.df.rename(columns={"Date": "ds", "Gold_Price_INR": "y"})
        # Initialize Prophet and add regressors
        self.model = Prophet()
        for reg in self.regressors:
            self.model.add_regressor(reg)
        # Fit model once
        self.model.fit(df_prophet)

    def _preprocess_data(self):
        """
        Loads CSV, expects these columns at minimum:
         - Date, Gold_Price_INR
        And optional/regressors: USD_Index, Oil_Price, Inflation_Rate, Interest_Rate
        Steps:
         - parse dates, drop NA date rows
         - group duplicates by date (mean)
         - set daily frequency, interpolate missing values (time-based)
        """
        df = pd.read_csv(self.csv_path)
        if "Date" not in df.columns or "Gold_Price_INR" not in df.columns:
            raise ValueError("CSV must contain 'Date' and 'Gold_Price_INR' columns.")
        # parse and keep relevant columns
        cols = ["Date", "Gold_Price_INR"] + [c for c in self.regressors if c in df.columns]
        df = df[[c for c in cols if c in df.columns]].dropna(subset=["Date"])
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).reset_index(drop=True)
        # group duplicates
        df = df.groupby("Date", as_index=False).mean()
        # set index to Date and resample to daily frequency
        df = df.set_index("Date").asfreq("D")
        # interpolate numeric columns by time
        df = df.interpolate(method="time").reset_index()
        return df

    def _extrapolate_regressor(self, reg, target_date):
        """
        If target_date is outside historical range, approximate regressor value:
        - If target date <= last date in df, simply return interpolated value (df has daily freq).
        - If target date > last date, compute simple linear trend from last N days and extrapolate.
        """
        df = self.df.set_index("Date")
        target_date = pd.to_datetime(target_date)
        if target_date in df.index:
            return float(df.loc[target_date, reg])

        last_date = df.index.max()
        if target_date < last_date:
            # interpolate between known points
            all_idx = df.index.union([target_date])
            df2 = df.reindex(all_idx)
            df2[reg] = df2[reg].interpolate(method="time")
            return float(df2.loc[target_date, reg])

        # target_date is after last known date -> extrapolate
        N = min(len(df), 30)  # use last up to 30 days to compute slope
        recent = df[reg].dropna().iloc[-N:]
        if recent.empty:
            # fallback: return last known value
            return float(df[reg].dropna().iloc[-1])
        # compute slope (units per day)
        y_last = recent.iloc[-1]
        y_first = recent.iloc[0]
        days = (recent.index[-1] - recent.index[0]).days or 1
        slope = (y_last - y_first) / days
        delta_days = (target_date - recent.index[-1]).days
        extrapolated = y_last + slope * delta_days
        return float(extrapolated)

    def predict_price(self, future_date):
        """
        Predict price for a single future_date (string 'YYYY-MM-DD' or pd.Timestamp).
        For each regressor, obtains value for that date via interpolation or extrapolation.
        Returns: rounded predicted_price (float)
        """
        ds = pd.to_datetime(future_date)
        future = pd.DataFrame({"ds": [ds]})
        # attach regressor values
        for reg in self.regressors:
            val = self._extrapolate_regressor(reg, ds)
            future[reg] = val
        forecast = self.model.predict(future)
        predicted_price = float(forecast["yhat"].iloc[0])
        return round(predicted_price, 2)

    def generate_trend_chart(self, pred_date=None, predicted_price=None):
        """
        Return a base64 PNG of historical smoothed series and predicted point.
        """
        df = self.df.copy()
        df["Smoothed"] = df["Gold_Price_INR"].rolling(window=7, min_periods=1).mean()
        plt.figure(figsize=(10, 5))
        plt.plot(df["Date"], df["Smoothed"], label="Smoothed Gold Price")
        if pred_date and predicted_price is not None:
            pd_dt = pd.to_datetime(pred_date)
            plt.scatter([pd_dt], [predicted_price], s=80, label=f"Predicted: ₹{predicted_price}")
            plt.text(pd_dt, predicted_price * 1.01, f"{pd_dt.date()}\n₹{predicted_price}",
                     ha='center', va='bottom', fontsize=9, weight='bold')
        plt.title("Gold Price Trend + Forecast (Smoothed Visuals)")
        plt.xlabel("Date")
        plt.ylabel("Price (INR)")
        plt.legend()
        plt.tight_layout()
        img = BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        chart_b64 = base64.b64encode(img.getvalue()).decode()
        plt.close()
        return chart_b64

    def evaluate_model(self, test_fraction=0.2):
        """
        Evaluate model on the tail of the dataset using the same regressor-extrapolation
        strategy. Splits data into train/test in time order and returns MAE, RMSE, MAPE.
        """
        df = self.df.copy().rename(columns={"Date": "ds", "Gold_Price_INR": "y"})
        split_index = int(len(df) * (1 - test_fraction))
        train = df.iloc[:split_index].reset_index(drop=True)
        test = df.iloc[split_index:].reset_index(drop=True)

        # Train a fresh Prophet with same regressor config on train
        model = Prophet()
        for reg in self.regressors:
            model.add_regressor(reg)
        model.fit(train)

        # prepare test input: for each test ds, provide regressor values from the original df (interpolated)
        test_input = test[["ds"]].copy()
        for reg in self.regressors:
            # for test rows, values exist in original df because df was used to create test
            test_input[reg] = test[reg].values

        forecast = model.predict(test_input)
        y_true = test["y"].values
        y_pred = forecast["yhat"].values

        mae = mean_absolute_error(y_true, y_pred)
        rmse = mean_squared_error(y_true, y_pred, squared=False)
        mape = (np.mean(np.abs((y_true - y_pred) / y_true))) * 100
        return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "Accuracy%": 100 - mape}
