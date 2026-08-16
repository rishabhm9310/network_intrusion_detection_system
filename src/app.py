"""
Streamlit GUI for the UNSW-NB15 Network Intrusion Detection System.
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px
from inference import NIDSPredictor

st.set_page_config(page_title="Network Intrusion Detector", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_predictor():
    return NIDSPredictor()


predictor = load_predictor()

st.title("🛡️ Network Intrusion Detection System")
st.caption("Multi-class attack classification on the UNSW-NB15 dataset (XGBoost)")

tab1, tab2, tab3 = st.tabs(["🔍 Single Connection", "📁 Batch CSV", "📊 Model Performance"])

# ---------------------------------------------------------------- Tab 1
with tab1:
    st.subheader("Classify a single network connection")
    col1, col2, col3 = st.columns(3)

    with col1:
        proto = st.selectbox("Protocol", ["tcp", "udp", "arp", "ospf", "sctp", "other"])
        service = st.selectbox(
            "Service",
            ["none", "http", "dns", "ftp", "ftp-data", "smtp", "ssh", "ssl", "pop3", "snmp", "irc", "radius"],
        )
        state = st.selectbox("Connection state", ["fin", "con", "int", "req", "rst", "eco", "par", "no", "urn"])
        dur = st.number_input("Duration (sec)", value=0.0, format="%.4f")

    with col2:
        sttl = st.number_input("Source TTL", value=254, step=1)
        dttl = st.number_input("Destination TTL", value=0, step=1)
        sbytes = st.number_input("Source bytes", value=0, step=1)
        dbytes = st.number_input("Destination bytes", value=0, step=1)

    with col3:
        spkts = st.number_input("Source packets", value=0, step=1)
        dpkts = st.number_input("Destination packets", value=0, step=1)
        rate = st.number_input("Packet rate", value=0.0, format="%.2f")
        ct_dst_sport_ltm = st.number_input("# conns to same dst port (last 100)", value=0, step=1)

    if st.button("Classify connection", type="primary"):
        record = {
            "proto": proto, "service": service, "state": state, "dur": dur,
            "sttl": sttl, "dttl": dttl, "sbytes": sbytes, "dbytes": dbytes,
            "spkts": spkts, "dpkts": dpkts, "rate": rate,
            "ct_dst_sport_ltm": ct_dst_sport_ltm,
        }
        label, proba = predictor.predict_record(record)

        if label == "Normal":
            st.success(f"### ✅ Predicted: {label}")
        else:
            st.error(f"### 🚨 Predicted: {label}")

        if proba:
            proba_df = pd.DataFrame(
                sorted(proba.items(), key=lambda x: -x[1]), columns=["Attack Category", "Probability"]
            )
            fig = px.bar(proba_df, x="Probability", y="Attack Category", orientation="h",
                         color="Probability", color_continuous_scale="Reds")
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=400)
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("Batch classification from CSV")
    st.caption("Upload a CSV with UNSW-NB15-schema columns (proto, service, state, dur, sbytes, ... etc.)")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        df = pd.read_csv(uploaded, low_memory=False)
        with st.spinner("Classifying..."):
            preds = predictor.predict_dataframe(df)
        df["predicted_attack_cat"] = preds

        st.success(f"Classified {len(df)} records")
        col1, col2 = st.columns([1, 1])
        with col1:
            counts = df["predicted_attack_cat"].value_counts().reset_index()
            counts.columns = ["Category", "Count"]
            fig = px.pie(counts, names="Category", values="Count", title="Predicted attack distribution")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.dataframe(df["predicted_attack_cat"].value_counts())

        st.dataframe(df.head(100))
        st.download_button(
            "Download predictions as CSV",
            df.to_csv(index=False).encode("utf-8"),
            "predictions.csv",
            "text/csv",
        )

# ---------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("Model comparison")
    try:
        results = pd.read_csv("../reports/model_comparison.csv")
        st.dataframe(results.style.highlight_max(subset=["accuracy", "f1_macro"], color="lightgreen"))

        fig = px.bar(
            results.sort_values("f1_macro"), x="f1_macro", y="model", orientation="h",
            title="Macro F1-score by model", color="f1_macro", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Macro F1 is used as the primary metric (rather than raw accuracy) because "
            "UNSW-NB15 is heavily class-imbalanced — e.g. Worms has 130 samples vs. "
            "Normal's 56,000 — and macro F1 weighs all classes equally."
        )
    except FileNotFoundError:
        st.warning("Run src/train_models.py first to generate the comparison report.")
