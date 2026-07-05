"""
src/indexing/build_index.py
================================================================
This project's equivalent of the template's "training" step.
There's no model being FIT here (no loss function, no gradients) --
this builds the FAISS similarity index and artist/genre centroids
from the engineered feature matrix (Chapter 5-10, 12).

Run this any time feature_matrix.csv changes (e.g. after a
data-cleaning fix like Chapter 14's duplicate-detection patch).
"""

import sys
import pandas as pd
import numpy as np
import faiss
import joblib
from pathlib import Path

sys.path.insert(0, ".")
from src.config.loader import Config
from src.utils.logger import get_logger


def build_index(config: Config):
    logger = get_logger(__name__, config.paths.log_file, config.logging.level)

    fm = pd.read_csv(config.paths.feature_matrix)
    df = pd.read_csv(config.paths.clean_data)
    feature_cols = [c for c in fm.columns if c != 'track_id']

    X = np.ascontiguousarray(fm[feature_cols].values.astype('float32'))
    faiss.normalize_L2(X)

    index = faiss.IndexFlatIP(X.shape[1])   # Chapter 10's chosen production approach
    index.add(X)
    logger.info(f"Built FAISS index: {index.ntotal} vectors, {X.shape[1]} dimensions")

    # Precompute centroids (Chapter 12) -- expensive, so done once here, not per-request
    X_unnormalized = fm[feature_cols].values
    artist_centroids = {
        artist: X_unnormalized[idx.to_numpy()].mean(axis=0)
        for artist, idx in df.groupby('artists').groups.items()
    }
    genre_centroids = {
        genre: X_unnormalized[idx.to_numpy()].mean(axis=0)
        for genre, idx in df.groupby('track_genre').groups.items()
    }
    logger.info(f"Built centroids: {len(artist_centroids)} artists, {len(genre_centroids)} genres")

    Path(config.paths.faiss_index).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, config.paths.faiss_index)
    joblib.dump({"artist": artist_centroids, "genre": genre_centroids}, config.paths.centroids)
    logger.info(f"Saved index to {config.paths.faiss_index}, centroids to {config.paths.centroids}")


if __name__ == "__main__":
    config = Config("configs/config.yaml")
    build_index(config)