"""Grid-search over K values and distance metrics for Fashion-MNIST KNN."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from tensorflow.keras.datasets import fashion_mnist


def extract_hog_features(images: np.ndarray) -> np.ndarray:
    """Compute HOG feature vectors for a batch of 28x28 grayscale images."""
    hog_feats = []
    for img in images:
        img_norm = img.astype("float32") / 255.0
        feats = hog(
            img_norm,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
            feature_vector=True,
        )
        hog_feats.append(feats)
    return np.stack(hog_feats)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KNN grid-search on Fashion-MNIST (HOG features)"
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=[1, 3, 5, 7, 9],
        help="List of k (neighbors) to evaluate",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        type=str,
        choices=["euclidean", "manhattan"],
        default=["euclidean", "manhattan"],
        help="Distance metrics to test",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of data used for validation",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/classification",
        help="Directory where CSV and plot will be stored",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    X = np.concatenate([x_train, x_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)

    print("Extracting HOG features for Fashion-MNIST...")
    X_hog = extract_hog_features(X)
    print(f"HOG shape: {X_hog.shape}")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_hog, y, test_size=args.test_size, random_state=42, stratify=y
    )

    results = []
    for metric in args.metrics:
        for k in args.k_values:
            print(f"Evaluating k={k}, metric={metric}...")
            knn = KNeighborsClassifier(n_neighbors=k, metric=metric, n_jobs=-1)
            knn.fit(X_tr, y_tr)
            preds = knn.predict(X_val)

            acc = accuracy_score(y_val, preds)
            prec = precision_score(y_val, preds, average="weighted", zero_division=0)
            rec = recall_score(y_val, preds, average="weighted", zero_division=0)
            f1 = f1_score(y_val, preds, average="weighted", zero_division=0)

            results.append(
                {
                    "k": k,
                    "metric": metric,
                    "accuracy": acc,
                    "precision_weighted": prec,
                    "recall_weighted": rec,
                    "f1_weighted": f1,
                }
            )
            print(f"  -> acc={acc:.4f}, prec={prec:.4f}, rec={rec:.4f}, f1={f1:.4f}")

    csv_path = out_dir / "grid_metrics.csv"
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print(f"Grid metrics saved to {csv_path}")

    plt.figure(figsize=(8, 5))
    for metric in args.metrics:
        ks = [r["k"] for r in results if r["metric"] == metric]
        accs = [r["accuracy"] for r in results if r["metric"] == metric]
        plt.plot(ks, accs, marker="o", linewidth=2, label=metric.capitalize())

    plt.title("KNN Accuracy vs. K on Fashion-MNIST (HOG Features)")
    plt.xlabel("Number of Neighbors (K)")
    plt.ylabel("Validation Accuracy")
    plt.ylim(0.75, 0.90)
    plt.xticks(args.k_values)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(title="Distance Metric")
    plot_path = out_dir / "accuracy_vs_k.png"
    plt.savefig(plot_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Accuracy plot saved to {plot_path}")


if __name__ == "__main__":
    main()
