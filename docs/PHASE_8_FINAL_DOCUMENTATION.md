# FashionFind AI — Phase 8: Integration, Verification, and Final Documentation

**Status:** complete for the local academic prototype  
**Verification environment:** Windows, project virtual environment, 30 November 2026

## 1. Integrated workflow

The Home page accepts a JPG, JPEG, or PNG outfit photo and runs the following pipeline:

1. The detector attempts YOLOv8 pose, then YOLO object detection, then the OpenCV fallback.
2. Detected regions are cropped and saved under `data/processed/session_uploads/`.
3. Each crop is preprocessed into a Fashion-MNIST-like 28×28 grayscale image; a 144-value HOG vector is passed to the saved KNN classifier.
4. A region constraint and optional heuristic color prior refine the displayed category. The app derives a color/category query for retailer search pages.
5. A separate HOG+HSV feature vector queries the KNN product index. Matches are ranked by distance and can be filtered by related categories.
6. The local catalog supplies sample product rows and sample prices. The UI sorts those values and flags the cheapest row within the displayed local results.
7. Streamlit exposes Home, Image Analysis, Visual Search, Product Search & Price Comparison, and Model Performance pages.

```mermaid
flowchart LR
    A[Outfit upload] --> B[YOLO / OpenCV regions]
    B --> C[Garment crops]
    C --> D[HOG 144 values]
    D --> E[KNN classifier]
    C --> F[HOG + HSV]
    F --> G[KNN nearest neighbors]
    E --> H[Category and color query]
    G --> I[Local catalog matches]
    I --> J[Sample-price sorting]
    H --> K[Retailer search pages]
    J --> L[Streamlit results]
    K --> L
```

## 2. Deliverables and component map

| Deliverable | Project location | Integrated behavior |
|---|---|---|
| KNN classification and prediction | `src/classification/train_knn.py`, `src/classification/predict.py` | Loads/saves a scikit-learn KNN model; predicts from cropped garment images. |
| KNN model evaluation | `src/classification/evaluate_knn_grid.py`, `outputs/classification/` | Grid metrics, confusion matrix, accuracy plot, and JSON metrics are displayed on Model Performance. |
| Clothing detection and crops | `src/detection/clothing_detector.py` | Optional YOLO pose/object detectors with OpenCV fallback. |
| Visual product retrieval | `src/similarity/feature_extractor.py`, `src/similarity/knn_index.py` | Builds/loads a separate nearest-neighbor index and returns product distances/scores. |
| Catalog search and price ordering | `src/product_search/catalog_query.py`, `data/raw/product_catalog.csv` | Queries local product IDs, attaches sample prices, and generates retailer search URLs. |
| Portable catalog image paths | `src/product_catalog/paths.py` | Resolves project-relative catalog assets and older absolute paths, allowing project relocation. |
| Streamlit interface | `src/app/main.py`, `src/app/views/` | All five user-facing views are registered in the navigation. |
| End-to-end verification | `src/verify_pipeline.py` | Exercises image detection/cropping, classification, query generation, similarity search, catalog comparison, and view imports. |
| Setup and project guide | `README.md`, `requirements.txt` | Windows setup, architecture, commands, dataset notes, evaluation, and limitations. |

## 3. Verification performed

The Phase 8 integration checks were run against the supplied local project assets:

| Check | Result |
|---|---|
| `python -m src.verify_pipeline` | **Passed.** Generated a deterministic outfit image; detected three regions; classified each; returned five visual matches; found catalog price rows and a cheapest flag for each. |
| Streamlit startup on `127.0.0.1:8517` | **Passed.** Server started successfully. |
| `GET /_stcore/health` | **Passed.** Returned `ok`. |
| `python -m compileall -q src` | **Passed.** No Python syntax errors. |
| Catalog file/image consistency | **Passed.** 30 catalog rows, 30 unique products, all 30 referenced local images exist. |

The verification script's sample predictions and top matches are smoke-test outputs only. One sample upper-garment crop was classified as `T-shirt/top`, one lower crop as `Trouser`, and one footwear crop as `Sandal`; this does not establish real-world accuracy. Product images and sample output are available locally, but retrieval quality was not judged by a human relevance study.

To repeat the checks from the project root:

```powershell
python -m src.verify_pipeline
python -m compileall -q src
python -m streamlit run src/app/main.py --server.address 127.0.0.1 --server.port 8501
```

Then open `http://127.0.0.1:8501` and check `http://127.0.0.1:8501/_stcore/health` for `ok`.

## 4. Model evaluation record

The saved classification artifacts report `k=11`, Manhattan distance, with accuracy `0.8400`, weighted precision `0.8407`, weighted recall `0.8400`, and weighted F1 `0.8398`. The confusion matrix, per-class report, and K/distance grid are saved in `outputs/classification/`.

The scripts combine the canonical 60,000 training and 10,000 test images, then make a stratified 80/20 split with a fixed seed. Consequently this score is a validation estimate on a random split of the combined 70,000 examples. It is not a result on the untouched official Fashion-MNIST test set. It measures the isolated-image classification experiment only—not full-body detection, real-photo classification, or search relevance.

## 5. Data sources, licensing, and reproducibility

- **Fashion-MNIST:** upstream dataset has 70,000 28×28 grayscale images in ten classes. The [Zalando Research repository](https://github.com/zalandoresearch/fashion-mnist) publishes the data under MIT; preserve the license notice if copying or redistributing it.
- **Fashionpedia (recommended future detector/segmenter data):** the official site reports 48,825 images and apparel segmentation/attribute annotations. Its [license page](https://fashionpedia.github.io/home/data_license.html) says annotations/ontology are CC BY 4.0, while image copyright remains with image owners and source-site terms apply. Review rights for the actual images before use.
- **DeepFashion2 (recommended future detection/retrieval benchmark):** the [official repository](https://github.com/switchablenorms/DeepFashion2) requires form/password-based access. Treat the images as research-only according to the published dataset terms; do not redistribute them or assume commercial rights.
- **Current retrieval catalog:** `data/raw/product_catalog.csv` currently contains 30 entries and 30 unique products, each under the single platform name `Online Fashion Catalog`. Prices are local sample values and do not represent verified or live offers.
- Catalog image references are now project-relative, and image consumers resolve them against the project directory. Older absolute references are also supported when the corresponding files remain in this project.
- **Optional fetch script:** `src/product_catalog/fetch_real_catalog.py` creates retailer-style price variations and search URLs from third-party sample data. Those generated retailer prices are not verified offers. Do not use this script's output to claim live price comparison.
- **Generated data:** `src/product_catalog/create_mock_catalog.py` creates synthetic garment drawings and synthetic price variants. Running it overwrites the current catalog and corresponding image files.

## 6. Known limitations and next work for a production-grade system

1. Train/evaluate a real-garment classifier or adapt KNN features on a permitted fashion dataset; keep the Fashion-MNIST result as the academic baseline.
2. Evaluate detector precision/recall and crop quality on licensed, annotated outfit images. Current pose and proportional splits produce coarse regions, not garment masks.
3. Add a permitted retailer API/partner feed with listing IDs, current prices, currency, timestamps, and direct product URLs before calling any offer live or comparing stores.
4. Evaluate retrieval using labeled query/product relevance pairs. Current HOG+HSV distance is a baseline and its displayed normalized score is not a probability.
5. Rebuild the product feature index after changing the catalog or its images (`python -m src.similarity.knn_index`). The cache is stored under `data/processed/similarity/`.
6. KNN training and product indexing run on CPU. YOLO can use CUDA only if the installed PyTorch build and NVIDIA driver support it; confirm with `python -c "import torch; print(torch.cuda.is_available())"`.

## 7. Final run commands

```powershell
# Install (Python 3.12 recommended for the supplied TensorFlow dependency)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Optional: regenerate local synthetic catalog data (overwrites the current catalog/images)
python -m src.product_catalog.create_mock_catalog

# Build the visual index after creating/changing the catalog
python -m src.similarity.knn_index

# Verify integration and launch
python -m src.verify_pipeline
python -m streamlit run src/app/main.py --server.address 127.0.0.1 --server.port 8501
```

**Phase 8 conclusion:** the components are connected and the local end-to-end path and Streamlit health check pass. The result is a working coursework prototype with clearly bounded sample price data; live cross-retailer comparison, validated real-world detection, and measured real-photo classification remain outside the verified scope.
