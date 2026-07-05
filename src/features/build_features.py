"""
src/features/build_features.py
================================================================
Feature engineering (Chapter 5): turns dataset_clean.csv into the
full engineered feature matrix -- cyclical key encoding, one-hot
genre/time_signature, and the tuned GENRE_WEIGHT down-weighting.
"""

import pandas as pd
import numpy as np


def build_feature_matrix(df: pd.DataFrame, genre_weight: float = 0.3) -> pd.DataFrame:
    df = df.copy()

    # Cyclical encoding for key (Chapter 5) -- fixes the "key 11 and key 0
    # are musically adjacent" problem that plain integers get wrong
    df['key_sin'] = np.sin(2 * np.pi * df['key'] / 12)
    df['key_cos'] = np.cos(2 * np.pi * df['key'] / 12)

    ts_dummies = pd.get_dummies(df['time_signature'], prefix='ts').astype(np.float64)
    genre_dummies = pd.get_dummies(df['track_genre'], prefix='genre').astype(np.float64)

    audio_cols = ['danceability', 'energy', 'speechiness', 'acousticness',
                  'instrumentalness', 'liveness', 'valence']
    scaled_cols = ['tempo_scaled', 'loudness_capped_scaled', 'duration_ms_log_scaled']

    audio_block = df[audio_cols].astype(np.float64)
    scaled_block = df[scaled_cols].astype(np.float64)
    small_cat_block = pd.DataFrame({
        'mode': df['mode'].astype(np.float64),
        'explicit': df['explicit'].astype(np.float64),
        'key_sin': df['key_sin'],
        'key_cos': df['key_cos'],
    })

    # GENRE_WEIGHT tuned in Chapter 11 via grid search -- see configs/config.yaml
    weighted_genre = genre_dummies * genre_weight

    feature_matrix = pd.concat(
        [audio_block, scaled_block, small_cat_block, ts_dummies, weighted_genre],
        axis=1
    )
    feature_matrix.insert(0, 'track_id', df['track_id'].values)
    return feature_matrix


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.config.loader import Config

    config = Config("configs/config.yaml")
    df = pd.read_csv(config.paths.clean_data)
    fm = build_feature_matrix(df, genre_weight=config.feature_engineering.genre_weight)
    fm.to_csv(config.paths.feature_matrix, index=False)
    print(f"Built feature matrix: {fm.shape}")