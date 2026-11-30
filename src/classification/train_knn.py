import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from skimage.feature import hog
from tensorflow.keras.datasets import fashion_mnist

def extract_hog_features(images, pixels_per_cell=(8, 8), cells_per_block=(2, 2), orientations=9):
    """Extract HOG descriptors from a batch of images.
    Args:
        images (np.ndarray): Array of shape (N, H, W) with pixel values 0‑255.
        pixels_per_cell, cells_per_block, orientations: HOG parameters.
    Returns:
        np.ndarray: Feature matrix of shape (N, D).
    """
    hog_features = []
    for img in images:
        # skimage expects float images in [0, 1] for proper scaling
        img = img.astype('float32') / 255.0
        feat = hog(
            img,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm='L2-Hys',
            transform_sqrt=True,
            feature_vector=True,
        )
        hog_features.append(feat)
    return np.stack(hog_features)

def main():
    parser = argparse.ArgumentParser(description='Train KNN classifier on Fashion‑MNIST using HOG features')
    parser.add_argument('--k', type=int, default=5, help='Number of neighbors')
    parser.add_argument('--metric', type=str, default='euclidean', choices=['euclidean', 'manhattan'], help='Distance metric')
    parser.add_argument('--test-size', type=float, default=0.2, help='Proportion of data for test split')
    parser.add_argument('--output-dir', type=str, default='outputs/classification', help='Directory to store model and reports')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load Fashion‑MNIST
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    X = np.concatenate([x_train, x_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)
    print(f'Dataset loaded: {X.shape[0]} samples, image size {X.shape[1:]}')

    # Extract HOG features
    print('Extracting HOG features …')
    X_hog = extract_hog_features(X)
    print(f'HOG feature shape: {X_hog.shape}')

    # Train‑test split (stratified)
    X_train, X_val, y_train, y_val = train_test_split(
        X_hog, y, test_size=args.test_size, random_state=42, stratify=y)

    # Train KNN
    print(f'Training KNN (k={args.k}, metric={args.metric}) …')
    knn = KNeighborsClassifier(n_neighbors=args.k, metric=args.metric, n_jobs=-1)
    knn.fit(X_train, y_train)

    # Predict on validation set
    y_pred = knn.predict(X_val)

    # Compute metrics
    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_val, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_val, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_val, y_pred)

    report = classification_report(y_val, y_pred, zero_division=0)
    metrics = {
        'k': args.k,
        'metric': args.metric,
        'accuracy': acc,
        'precision_weighted': prec,
        'recall_weighted': rec,
        'f1_weighted': f1,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
    }
    # Save metrics JSON
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    pd.Series(metrics).to_json(metrics_path, orient='index', indent=4)
    print(f'Metrics saved to {metrics_path}')

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, bbox_inches='tight')
    plt.close()
    print(f'Confusion matrix saved to {cm_path}')

    # Save trained model
    model_path = os.path.join(args.output_dir, 'knn_fashion_mnist.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(knn, f)
    print(f'Model saved to {model_path}')

if __name__ == '__main__':
    main()
