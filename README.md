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
│   ├── raw/dataset.csv              # original, untouched Kaggle CSV
│   ├── interim/                     # (unused currently -- reserved for
│   │                                    multi-stage cleaning if added later)
│   ├── processed/                   # dataset_clean.csv, feature_matrix.csv
│   └── external/                    # (unused currently)
├── notebooks/                       # one notebook per course chapter
├── src/
│   ├── config/loader.py             # config.yaml loader
│   ├── data/                        # Chapter 4 cleaning logic (to be added)
│   ├── features/build_features.py   # Chapter 5 feature engineering
│   ├── models/                      # (unused -- no learned model here)
│   ├── indexing/build_index.py      # Chapters 8-12: builds FAISS + centroids
│   ├── evaluation/                  # Chapter 9 metrics (to be added)
│   ├── inference/predict.py         # Chapter 12: serves recommendations
│   └── utils/logger.py              # structured logging
├── configs/config.yaml              # every tunable parameter, one place
├── models/                          # saved FAISS index + centroids (generated)
├── reports/                         # figures + evaluation CSVs
├── tests/                           # pytest suite, incl. Chapter 12 regression tests
├── logs/                            # runtime logs (generated)
├── requirements.txt
├── pyproject.toml
├── Dockerfile
└── Makefile
```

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
