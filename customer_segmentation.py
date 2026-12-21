"""
Customer Segmentation with Unsupervised Learning
================================================

Groups FLO's omnichannel customers into segments with K-Means and
hierarchical (Ward) clustering, and describes each segment.

Features: online / offline purchase counts and spend, recency and tenure.
They are log-transformed (they are strongly right-skewed) and scaled to 0-1.

Usage:
    python customer_segmentation.py --data data/flo_data_20K.csv
    python customer_segmentation.py --data data/flo_data_20K.csv --k-kmeans 6 --k-hierarchical 5
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:.1f}")

SEED = 42
FEATURES = ["order_num_total_ever_online", "order_num_total_ever_offline",
            "customer_value_total_ever_online", "customer_value_total_ever_offline", "recency", "tenure"]


def load_data(path):
    df = pd.read_csv(path)
    date_columns = [col for col in df.columns if "date" in col]
    df[date_columns] = df[date_columns].apply(pd.to_datetime)
    analysis_date = df["last_order_date"].max() + pd.Timedelta(days=2)
    df["recency"] = (analysis_date - df["last_order_date"]).dt.days      # days since the last purchase
    df["tenure"] = (df["last_order_date"] - df["first_order_date"]).dt.days  # days between first and last purchase
    return df


def prepare(df):
    """Log-transform (to reduce skewness) and scale the features to 0-1."""
    X = np.log1p(df[FEATURES])
    return pd.DataFrame(MinMaxScaler().fit_transform(X), columns=FEATURES, index=df.index)


def choose_k(X, output, k_range=range(2, 11), sample_size=5000):
    """Elbow (within-cluster sum of squares) and silhouette score for each k."""
    sample = X.sample(min(sample_size, len(X)), random_state=SEED)
    rows = []
    for k in k_range:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        rows.append({"k": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(sample, model.predict(sample))})
    scores = pd.DataFrame(rows).set_index("k")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    scores["inertia"].plot(marker="o", ax=axes[0], title="Elbow method (lower is tighter)")
    scores["silhouette"].plot(marker="o", ax=axes[1], title="Silhouette score (higher is better)")
    for ax in axes:
        ax.set_xlabel("Number of clusters (k)")
    fig.tight_layout()
    fig.savefig(output / "choosing_k.png", dpi=120)
    plt.close(fig)
    return scores


def plot_dendrogram(X, output, sample_size=5000):
    """Ward dendrogram on a random sample (the full linkage matrix needs a lot of memory)."""
    sample = X.sample(min(sample_size, len(X)), random_state=SEED)
    fig, ax = plt.subplots(figsize=(9, 5))
    dendrogram(linkage(sample, method="ward"), truncate_mode="lastp", p=15, show_contracted=True, ax=ax)
    ax.set_title("Hierarchical clustering dendrogram (Ward linkage)")
    fig.tight_layout()
    fig.savefig(output / "dendrogram.png", dpi=120)
    plt.close(fig)


def describe_segments(df, labels):
    summary = df[FEATURES].assign(segment=labels).groupby("segment").agg(["mean", "median"])
    summary[("customers", "count")] = pd.Series(labels).value_counts().sort_index().values
    return summary


def main():
    parser = argparse.ArgumentParser(description="Customer segmentation with K-Means and hierarchical clustering")
    parser.add_argument("--data", default="data/flo_data_20K.csv", help="Path to the input CSV")
    parser.add_argument("--output", default="output", help="Folder for results and figures")
    parser.add_argument("--k-kmeans", type=int, default=7, help="Number of K-Means clusters")
    parser.add_argument("--k-hierarchical", type=int, default=5, help="Number of hierarchical clusters")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True)
    df = load_data(args.data)
    X = prepare(df)

    print("Choosing the number of clusters (K-Means):")
    print(choose_k(X, output).to_string(float_format=lambda x: f"{x:.3f}"), "\n")

    kmeans = KMeans(n_clusters=args.k_kmeans, n_init=10, random_state=SEED).fit(X)
    df["kmeans_segment"] = kmeans.labels_
    print(f"K-Means with k = {args.k_kmeans}:")
    print(describe_segments(df, kmeans.labels_), "\n")

    plot_dendrogram(X, output)
    hierarchical = AgglomerativeClustering(n_clusters=args.k_hierarchical, linkage="ward").fit(X)
    df["hierarchical_segment"] = hierarchical.labels_
    print(f"Hierarchical clustering (Ward) with k = {args.k_hierarchical}:")
    print(describe_segments(df, hierarchical.labels_), "\n")

    print("How the two segmentations overlap (rows: K-Means, columns: hierarchical):")
    print(pd.crosstab(df["kmeans_segment"], df["hierarchical_segment"]))

    df[["master_id", "kmeans_segment", "hierarchical_segment"]].to_csv(output / "segments.csv", index=False)
    print(f"\nSegments and figures saved to {output}/")


if __name__ == "__main__":
    main()
