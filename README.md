# FashionFind AI

FashionFind AI is a local Streamlit demonstration of outfit-region detection, K-Nearest Neighbors (KNN) clothing classification, KNN visual product retrieval, and sample-catalog price sorting. KNN is used as both the Fashion-MNIST classifier and the nearest-neighbor retrieval method.

> **Scope:** this is an academic prototype. Catalog prices are sample values from one local catalog source, not verified current retailer offers. Retailer buttons open external search pages. The application does not fetch live prices.

## Run on Windows

Use Python 3.12 for the supplied TensorFlow dependency. From this directory, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run src/app/main.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The first classifier training run downloads Fashion-MNIST and requires internet access. Existing model and catalog assets are included in the working project; when setting up from a source-only checkout, use the commands below to regenerate them.

## Architecture

```mermaid
flowchart TD
    A[Upload outfit photo] --> B[YOLO Pose / YOLO / OpenCV region detection]
    B --> C[Garment region crops]
    C --> D[HOG 28x28 features]
    D --> E[KNN Fashion-MNIST classification]
    C --> F[HOG + HSV color features]
    F --> G[KNN nearest-neighbor product retrieval]
    E --> H[Category and color search query]
    G --> I[Local sample catalog and price sorting]
    H --> J[Retailer search links]
    I --> K[Streamlit results]
    J --> K
```

### Components

| Component | Implementation | Role and boundary |
|---|---|---|
| Classification | `src/classification/` | Scikit-learn `KNeighborsClassifier` trained on HOG features from Fashion-MNIST. Region constraints and color priors are applied at inference. |
| Detection | `src/detection/clothing_detector.py` | Optional YOLOv8 pose/object detection, then OpenCV fallback. The fallback estimates broad upper/lower/footwear regions; it is not a trained garment segmentation model. |
| Similarity | `src/similarity/` | HOG plus HSV features and scikit-learn `NearestNeighbors`; returns distances and normalized similarity values for the local catalog. |
| Catalog and search | `src/product_search/`, `src/product_catalog/` | Catalog lookups and external retailer search URLs. No marketplace API is configured. |
| Interface | `src/app/` | Streamlit pages for Home, Image Analysis, Visual Search, Product Search & Price Comparison, and Model Performance. |

## Project layout

```text
data/raw/product_catalog.csv        Local demo catalog
data/raw/product_images/            Catalog product images (if using generated demo data)
data/raw/yolov5/                     Optional local YOLO weights
data/processed/similarity/           Cached product feature vectors and KNN index
outputs/classification/              Saved classifier, metrics, grid results, and plots
src/                                 Application and ML source
src/product_catalog/paths.py         Portable catalog image-path resolver
docs/PHASE_8_FINAL_DOCUMENTATION.md  Phase 8 integration and verification record
```

## Dataset choices and use terms

| Task | Dataset | Why it fits | Limitations and terms |
|---|---|---|---|
| Initial classification | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 70,000 labeled 28×28 grayscale images in 10 categories; simple to reproduce for KNN coursework. | Tiny, isolated product images do not represent full-body photographs. The upstream repository publishes an MIT license; retain its notice when redistributing the dataset. |
| Detection and segmentation | [Fashionpedia](https://fashionpedia.github.io/home/index.html) | 48,825 images with apparel instance masks and fine-grained attributes. | The annotations and ontology are CC BY 4.0, but the images are owned by their respective sources and are subject to their source-site terms. Check rights image by image before reuse. |
| Detection, segmentation, and retrieval | [DeepFashion2](https://github.com/switchablenorms/DeepFashion2) | Consumer and shop images, 13 categories, boxes, masks, landmarks, and matching pairs. | Requires form/password-based access. The project describes non-commercial research terms; do not redistribute images or use commercially without permission. |
| Local product retrieval demonstration | `data/raw/product_catalog.csv` and its image paths | Allows offline KNN retrieval without scraping retailers. | The currently supplied catalog contains 30 product rows from one catalog source, not cross-retailer offers. Prices are not live or independently verified. |

Fashion-MNIST is used for the academic classifier baseline. The more realistic datasets are recommendations for future detector training/evaluation; this project does not claim to have trained YOLO on them.

## Model and evaluation

The classification pipeline normalizes Fashion-MNIST pixels to `[0, 1]`, extracts 144-dimensional HOG descriptors, then fits KNN. The training and grid scripts combine the canonical 60,000-image training split and 10,000-image test split before making a stratified 80/20 split (`random_state=42`). Therefore, the saved results are a reproducible held-out estimate from that combined pool, **not** a result on the untouched official test split.

The saved artifacts report the best tested grid setting as `k=11`, Manhattan distance:

| Measure | Saved value |
|---|---:|
| Accuracy | 0.8400 |
| Weighted precision | 0.8407 |
| Weighted recall | 0.8400 |
| Weighted F1 | 0.8398 |

The complete K sweep and confusion matrix are in `outputs/classification/`. These metrics describe only the Fashion-MNIST validation task. They do not measure real-photo crop classification, object detection, or visual-search relevance. At inference, body-region filtering and heuristic color priors can alter the raw KNN choice; those heuristics are not reflected in the saved metrics.

## Rebuild data and artifacts

Run from the project root. The catalog generator overwrites the current catalog and image files, so keep a backup if you have edited them.

```powershell
# Generate the synthetic example catalog and product images
python -m src.product_catalog.create_mock_catalog

# Build/rebuild the visual KNN index from the current catalog
python -m src.similarity.knn_index

# Train and save the KNN classifier and its evaluation artifacts (downloads Fashion-MNIST)
python -m src.classification.train_knn --k 11 --metric manhattan

# Compare k values and distance metrics
python -m src.classification.evaluate_knn_grid --k-values 1 3 5 7 9 11 13 15 --metrics euclidean manhattan
```

The optional `src/product_catalog/fetch_real_catalog.py` is not a live retailer integration. It fetches third-party sample product data and creates retailer-style price variants/search links; those values must not be presented as verified offers. Use a permitted shopping API or partner feed before making any live price claim.

## Verify and launch

```powershell
# End-to-end local pipeline check: detector/crops -> KNN -> retrieval -> price rows
python -m src.verify_pipeline

# Launch the application
python -m streamlit run src/app/main.py --server.address 127.0.0.1 --server.port 8501
```

The app can fall back to OpenCV when YOLO weights are absent or inference fails. KNN training/inference and catalog indexing use scikit-learn on CPU. YOLO uses the installed PyTorch device; verify `torch.cuda.is_available()` in the chosen environment before expecting RTX acceleration.

## Limitations

- The KNN classifier is trained on isolated grayscale 28×28 images, while uploaded crops are real photographs. The in-app conversion and region/category rules are pragmatic heuristics, not a validated real-photo classifier.
- Region crops can include background or multiple garments. OpenCV fallback regions are approximate.
- HOG and HSV similarity is a simple visual baseline. Similarity scores are normalized distances, not probabilities or judgments of style equivalence.
- The current catalog is small and has one catalog price per product. It cannot establish which retailer is cheapest.
- External retailer search links may change, and search results/availability depend on the destination site.
- The included `fetch_real_catalog.py` output is not proof of live retailer prices; do not treat synthetic price variants as market data.

For the integration test details and final verification record, see [Phase 8 final documentation](docs/PHASE_8_FINAL_DOCUMENTATION.md).
