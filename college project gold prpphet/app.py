from flask import Flask, render_template, request
from forecast_model import ForecastModel

app = Flask(__name__)

# Provide the CSV path and optionally the regressors you want to include.
REGRESSORS = ["USD_Index", "Oil_Price", "Inflation_Rate", "Interest_Rate"]
fm = ForecastModel(csv_path="gold_price_dataset_with_inr.csv", regressors=REGRESSORS)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        date = request.form.get("date")
        if not date:
            return render_template("home.html", error="Please select a date.")
        try:
            prediction = fm.predict_price(date)
            chart = fm.generate_trend_chart(date, prediction)
            return render_template("result.html", date=date, prediction=f"{prediction:,.2f}", chart=chart)
        except Exception as e:
            return render_template("home.html", error=f"Error: {e}")
    return render_template("home.html")

@app.route("/evaluate")
def evaluate():
    # Quick endpoint to evaluate on holdout; returns basic metrics
    metrics = fm.evaluate_model(test_fraction=0.2)
    # render a simple page or JSON; for now render a small HTML
    return f"MAE: {metrics['MAE']:.2f}, RMSE: {metrics['RMSE']:.2f}, MAPE: {metrics['MAPE']:.2f}%, Accuracy: {metrics['Accuracy%']:.2f}%"

if __name__ == "__main__":
    app.run(debug=True)
