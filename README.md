# Spotify Content-Based Recommendation System

Adapted from `ml-project-template` for a content-based recommender —
with one deliberate deviation from the template worth calling out
explicitly: **there is no "training" step.** This system has no loss
function or learned parameters; it engineers features and builds a
similarity index. The template's `src/training/` is replaced with
`src/indexing/`, and `src/inference/predict.py` loads that index
rather than a trained model checkpoint.

## Project Structure

```text
spotify-recommender/
├── data/
│   ├── raw/dataset.csv                  # original, untouched Kaggle CSV
│   ├── interim/                         # (unused currently)
│   ├── processed/                       # dataset_clean.csv, feature_matrix.csv
│   └── external/                        # (unused currently)
├── notebooks/                           # full course, one notebook per chapter
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_similarity_metrics.ipynb
│   ├── 06_baseline_recommender.ipynb
│   ├── 07_model_building.ipynb
│   ├── 08_evaluation.ipynb
│   ├── 09_model_comparison.ipynb
│   ├── 10_optimization.ipynb
│   ├── 11_recommendation_engine.ipynb
│   ├── 12_visualization.ipynb
│   └── 13_error_analysis.ipynb
│       # Chapters 15-16 have no notebook -- they ARE the src/, tests/,
│       # configs/, Dockerfile, Makefile, and app.py described below.
├── src/
│   ├── config/loader.py                 # config.yaml loader
│   ├── data/                            # Ch.4 cleaning logic, incl. the
│   │                                       Ch.14 cross-ID duplicate fix (TODO)
│   ├── features/build_features.py       # Ch.5 feature engineering
│   ├── models/                          # (unused -- no learned model here)
│   ├── indexing/build_index.py          # Ch.8-12: builds FAISS index + centroids
│   ├── evaluation/                      # Ch.9 metrics: precision@k, NDCG (TODO)
│   ├── inference/
│   │   ├── predict.py                   # Ch.12: CLI + core recommender class
│   │   └── api_service.py               # Ch.16: FastAPI + Redis serving layer
│   └── utils/logger.py                  # Ch.15: structured logging
├── configs/config.yaml                  # every tunable parameter, one place
├── models/                              # saved FAISS index + centroids (generated)
├── reports/
│   ├── figures/                         # all chapter plots (01-13 numbered)
│   ├── genre_weight_grid_search.csv     # Ch.11 tuning results
│   └── model_comparison.csv             # Ch.10 comparison results
├── tests/test_recommender.py            # pytest suite, incl. Ch.12 regression tests
├── logs/                                # runtime logs (generated)
├── app.py                               # Ch.16: Streamlit web app (all 8 functions)
├── requirements.txt
├── pyproject.toml
├── Dockerfile                           # builds the index (batch/CLI use)
├── Dockerfile.streamlit                 # runs the Streamlit web app
├── Makefile
├── .env.example
└── .gitignore

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place the Kaggle "Spotify Tracks Dataset" at `data/raw/dataset.csv`.

## Build the index (replaces the template's "train" step)

```bash
make build-index
# equivalent to:
python -m src.features.build_features
python -m src.indexing.build_index
```

## Get recommendations (inference)

```bash
make predict
# equivalent to:
python -m src.inference.predict --track "Blinding Lights" --n 10
```

## Run Tests

```bash
make test
```

## Docker

```bash
docker build -t spotify-recommender .
docker run spotify-recommender     # runs src.indexing.build_index by default
```

## Known limitations (see course Chapter 14 for full analysis)

- ~7% cross-ID duplicate content in the source data (same song, different `track_id`s) — visible directly in `predict` output today; fix is a stronger dedup key in `src/data/` (not yet implemented in this restructured layout).
- Modest indirect popularity bias (r≈0.37) surviving despite `popularity` being excluded from the feature vector.
- Low catalog coverage (~0.56% of tracks ever surfaced across sampled queries).

## Notes

- Keep `data/raw/` unchanged, always.
- `src/indexing/build_index.py` must be re-run any time `feature_matrix.csv` changes — it does NOT auto-detect staleness (see Chapter 15 practice exercise).
- Notebooks are for exploration only; anything reused in production lives in `src/`.
