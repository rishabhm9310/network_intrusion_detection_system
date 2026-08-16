"""
Command-line predictor for the Network Intrusion Detection System.

Usage:
    python predict_cli.py --interactive
    python predict_cli.py --csv path/to/records.csv
"""
import argparse
import pandas as pd
from inference import NIDSPredictor, RAW_NUMERIC_DEFAULTS, RAW_CATEGORICAL_DEFAULTS

# The subset of fields most worth asking about interactively - chosen from
# the trained model's feature importances (see reports/model_comparison.csv)
KEY_FIELDS = [
    ("proto", "categorical", "Protocol (e.g. tcp, udp, arp)"),
    ("service", "categorical", "Service (e.g. http, dns, ftp, none)"),
    ("state", "categorical", "Connection state (e.g. FIN, CON, INT, REQ)"),
    ("dur", "float", "Duration (seconds)"),
    ("sttl", "int", "Source-to-destination TTL"),
    ("dttl", "int", "Destination-to-source TTL"),
    ("sbytes", "int", "Source bytes"),
    ("dbytes", "int", "Destination bytes"),
    ("spkts", "int", "Source packets"),
    ("dpkts", "int", "Destination packets"),
    ("rate", "float", "Packet rate"),
    ("ct_dst_sport_ltm", "int", "# connections to same dst port (last 100)"),
    ("ct_srv_dst", "int", "# connections to same service+dst (last 100)"),
]


def prompt_interactive():
    print("Enter connection details (press Enter to accept the default shown).\n")
    record = {}
    for field, kind, desc in KEY_FIELDS:
        default = RAW_CATEGORICAL_DEFAULTS.get(field, RAW_NUMERIC_DEFAULTS.get(field))
        raw = input(f"{desc} [{default}]: ").strip()
        if raw == "":
            record[field] = default
        elif kind == "float":
            record[field] = float(raw)
        elif kind == "int":
            record[field] = int(float(raw))
        else:
            record[field] = raw
    return record


def main():
    parser = argparse.ArgumentParser(description="UNSW-NB15 Network Intrusion Detector")
    parser.add_argument("--interactive", action="store_true", help="Prompt for a single record")
    parser.add_argument("--csv", type=str, help="Path to a CSV of raw UNSW-NB15-schema records")
    args = parser.parse_args()

    predictor = NIDSPredictor()

    if args.csv:
        df = pd.read_csv(args.csv)
        preds = predictor.predict_dataframe(df)
        df["predicted_attack_cat"] = preds
        out_path = args.csv.replace(".csv", "_predictions.csv")
        df.to_csv(out_path, index=False)
        print(f"Predictions written to {out_path}")
        print(df["predicted_attack_cat"].value_counts())

    elif args.interactive:
        record = prompt_interactive()
        label, proba = predictor.predict_record(record)
        print(f"\nPredicted category: {label}")
        if proba:
            print("\nClass probabilities:")
            for cls, p in sorted(proba.items(), key=lambda x: -x[1]):
                print(f"  {cls:<16} {p:.3f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
