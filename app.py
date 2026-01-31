from flask import Flask, request, render_template, redirect, url_for
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

prediction_cache = None

@app.route("/")
def home():
    global prediction_cache
    result = prediction_cache
    prediction_cache = None
    return render_template("index.html", prediction_text=result)

@app.route("/predict", methods=["POST"])
def predict():
    global prediction_cache
    data = request.form.to_dict()
    data = {k: float(v) for k, v in data.items()}
    df = pd.DataFrame([data], columns=columns)
    prediction = model.predict(df)[0]
    prediction_cache = "Loan Approved" if prediction == 1 else "Loan Rejected"
    return redirect(url_for("home"))

if __name__ == "__main__":
    app.run(debug=True)
