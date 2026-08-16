"""
Flask GUI for the UNSW-NB15 Network Intrusion Detection System.
Run with: python app_flask.py
Then open http://localhost:5000 in your browser.
"""
import os
import io
import pandas as pd
from flask import Flask, render_template, request, send_file

from inference import NIDSPredictor

app = Flask(__name__)
predictor = NIDSPredictor()

# holds the last batch prediction result in memory so it can be downloaded
_last_batch_df = None


@app.route("/")
def index():
    return render_template("index.html", model_name="XGBoost", result=None, batch_result=None)


@app.route("/predict", methods=["POST"])
def predict():
    form = request.form
    record = {
        "proto": form["proto"],
        "service": form["service"],
        "state": form["state"],
        "dur": float(form["dur"]),
        "sttl": int(form["sttl"]),
        "dttl": int(form["dttl"]),
        "sbytes": int(form["sbytes"]),
        "dbytes": int(form["dbytes"]),
        "spkts": int(form["spkts"]),
        "dpkts": int(form["dpkts"]),
        "rate": float(form["rate"]),
        "ct_dst_sport_ltm": int(form["ct_dst_sport_ltm"]),
    }

    label, proba = predictor.predict_record(record)
    proba_sorted = sorted(proba.items(), key=lambda x: -x[1]) if proba else []

    result = {"label": label, "proba": proba_sorted}
    return render_template("index.html", model_name="XGBoost", result=result, batch_result=None)


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    global _last_batch_df

    file = request.files["file"]
    df = pd.read_csv(file, low_memory=False)
    preds = predictor.predict_dataframe(df)
    df["predicted_attack_cat"] = preds

    _last_batch_df = df
    counts = df["predicted_attack_cat"].value_counts()
    batch_result = {"total": len(df), "counts": list(counts.items())}

    return render_template("index.html", model_name="XGBoost", result=None, batch_result=batch_result)


@app.route("/download_predictions")
def download_predictions():
    if _last_batch_df is None:
        return "No predictions available yet. Upload a CSV first.", 400

    buf = io.BytesIO()
    _last_batch_df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
        buf, mimetype="text/csv", as_attachment=True, download_name="predictions.csv"
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
