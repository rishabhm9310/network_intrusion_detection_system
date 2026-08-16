"""
Shared inference utilities: loads trained artifacts and turns a raw
UNSW-NB15-style record (dict or DataFrame) into a prediction.
Used by both predict_cli.py and app.py so the two stay in sync.
"""
import os
import joblib
import pandas as pd
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# Raw numeric columns expected in an UNSW-NB15 record (pre-encoding),
# excluding id/label/attack_cat. Anything not supplied defaults to 0.
RAW_NUMERIC_DEFAULTS = {
    "dur": 0.0, "spkts": 0, "dpkts": 0, "sbytes": 0, "dbytes": 0, "rate": 0.0,
    "sttl": 0, "dttl": 0, "sload": 0.0, "dload": 0.0, "sloss": 0, "dloss": 0,
    "sinpkt": 0.0, "dinpkt": 0.0, "sjit": 0.0, "djit": 0.0, "swin": 0,
    "stcpb": 0, "dtcpb": 0, "dwin": 0, "tcprtt": 0.0, "synack": 0.0,
    "ackdat": 0.0, "smean": 0, "dmean": 0, "trans_depth": 0,
    "response_body_len": 0, "ct_srv_src": 0, "ct_state_ttl": 0,
    "ct_dst_ltm": 0, "ct_src_dport_ltm": 0, "ct_dst_sport_ltm": 0,
    "ct_dst_src_ltm": 0, "is_ftp_login": 0, "ct_ftp_cmd": 0,
    "ct_flw_http_mthd": 0, "ct_src_ltm": 0, "ct_srv_dst": 0,
    "is_sm_ips_ports": 0,
}
RAW_CATEGORICAL_DEFAULTS = {"proto": "tcp", "service": "none", "state": "fin"}

TOP_PROTOS = ["tcp", "udp", "arp", "ospf", "unas", "sctp", "any", "gre", "sun-nd", "swipe"]


class NIDSPredictor:
    def __init__(self, model_dir=MODEL_DIR, model_name="best_model.pkl"):
        self.model = joblib.load(os.path.join(model_dir, model_name))
        self.scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
        self.target_encoder = joblib.load(os.path.join(model_dir, "target_encoder.pkl"))
        self.feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))

    def _encode_record(self, record: dict) -> pd.DataFrame:
        row = {**RAW_NUMERIC_DEFAULTS, **RAW_CATEGORICAL_DEFAULTS, **record}

        proto = row["proto"].strip().lower()
        proto = proto if proto in TOP_PROTOS else "other"
        service = row["service"].strip().lower()
        state = row["state"].strip().lower()

        vec = {name: 0 for name in self.feature_names}
        for col in RAW_NUMERIC_DEFAULTS:
            if col in vec:
                vec[col] = row[col]

        proto_col = f"proto_{proto}"
        service_col = f"service_{service}"
        state_col = f"state_{state}"
        if proto_col in vec:
            vec[proto_col] = 1
        if service_col in vec:
            vec[service_col] = 1
        if state_col in vec:
            vec[state_col] = 1

        return pd.DataFrame([vec], columns=self.feature_names)

    def predict_record(self, record: dict):
        X = self._encode_record(record)
        X_scaled = self.scaler.transform(X)
        pred = self.model.predict(X_scaled)[0]
        label = self.target_encoder.inverse_transform([pred])[0]

        proba = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_scaled)[0]
            proba = dict(zip(self.target_encoder.classes_, probs))

        return label, proba

    def predict_dataframe(self, df: pd.DataFrame):
        """Batch prediction for a raw UNSW-NB15-schema dataframe."""
        results = []
        for _, row in df.iterrows():
            label, proba = self.predict_record(row.to_dict())
            results.append(label)
        return results
