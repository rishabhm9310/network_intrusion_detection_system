"""
Exploratory Data Analysis for the UNSW-NB15 dataset.
Generates summary stats and plots into reports/eda/.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw_UNSW_NB15.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "eda")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False)

    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print("\nAttack category distribution:\n", df["attack_cat"].value_counts())

    df.describe().to_csv(os.path.join(OUT_DIR, "summary_stats.csv"))

    # Class distribution
    plt.figure(figsize=(10, 5))
    order = df["attack_cat"].value_counts().index
    sns.countplot(data=df, y="attack_cat", order=order, hue="attack_cat", legend=False)
    plt.title("Attack Category Distribution")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "attack_cat_distribution.png"), dpi=120)
    plt.close()

    # Protocol distribution by label
    plt.figure(figsize=(8, 5))
    top_protos = df["proto"].value_counts().nlargest(8).index
    sns.countplot(data=df[df["proto"].isin(top_protos)], x="proto", hue="label")
    plt.title("Protocol Usage: Normal (0) vs Attack (1)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "protocol_vs_label.png"), dpi=120)
    plt.close()

    # Correlation heatmap for numeric features
    numeric_df = df.select_dtypes(include="number").drop(columns=["id", "label"], errors="ignore")
    corr = numeric_df.corr()
    plt.figure(figsize=(16, 14))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "correlation_heatmap.png"), dpi=100)
    plt.close()

    # Duration distribution by attack category
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x="attack_cat", y="dur", hue="attack_cat", legend=False)
    plt.xticks(rotation=45, ha="right")
    plt.yscale("symlog")
    plt.title("Connection Duration by Attack Category (log scale)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "duration_by_attack_cat.png"), dpi=120)
    plt.close()

    print(f"\nEDA plots and stats saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
