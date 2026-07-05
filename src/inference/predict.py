"""
src/inference/predict.py
================================================================
The template's "predict" layer: loads the ALREADY-BUILT index and
centroids (from src/indexing/build_index.py) and serves recommendations.
Deliberately does NOT rebuild the index -- that's indexing's job.
This module should start up fast, which is the whole point of
separating index-building from serving.
"""

import sys
import argparse
import pandas as pd
import numpy as np
import faiss
import joblib

sys.path.insert(0, ".")
from src.config.loader import Config
from src.utils.logger import get_logger


class SpotifyRecommender:
    def __init__(self, config: Config):
        self.logger = get_logger(__name__, config.paths.log_file, config.logging.level)
        self.df = pd.read_csv(config.paths.clean_data)
        fm = pd.read_csv(config.paths.feature_matrix)
        self.feature_cols = [c for c in fm.columns if c != 'track_id']

        self.index = faiss.read_index(config.paths.faiss_index)
        centroids = joblib.load(config.paths.centroids)
        self._artist_centroids = centroids["artist"]
        self._genre_centroids = centroids["genre"]

        self.X = fm[self.feature_cols].values.astype('float32')
        self.track_id_to_idx = {tid: i for i, tid in enumerate(fm['track_id'].values)}
        self.logger.info(f"Loaded recommender: {self.index.ntotal} tracks ready to serve")

    def _search(self, query_vec, n, exclude_idx=None):
        query_vec = np.ascontiguousarray(query_vec.reshape(1, -1).astype('float32'))
        faiss.normalize_L2(query_vec)
        k = n + (len(exclude_idx) if exclude_idx else 0) + 5
        _, idx = self.index.search(query_vec, k)
        idx = idx[0]
        if exclude_idx:
            idx = [i for i in idx if i not in exclude_idx]
        return idx[:n]

    def _format(self, idx_list):
        cols = ['track_name', 'artists', 'track_genre', 'popularity']
        return self.df.iloc[idx_list][cols].reset_index(drop=True)

    def _match_artist(self, artist_name):
        all_artists = list(self._artist_centroids.keys())
        exact = [a for a in all_artists if a.lower() == artist_name.lower()]
        if exact:
            return exact[0]
        substring = [a for a in all_artists if artist_name.lower() in a.lower()]
        if not substring:
            raise ValueError(f"No artist found matching '{artist_name}'")
        return substring[0]

    def recommend_song(self, track_name, n=10, artist_hint=None):
        matches = self.df[self.df['track_name'].str.contains(track_name, case=False, na=False)]
        if artist_hint:
            matches = matches[matches['artists'].str.contains(artist_hint, case=False, na=False)]
        if matches.empty:
            self.logger.warning(f"No track found matching '{track_name}'")
            raise ValueError(f"No track found matching '{track_name}'")
        qi = self.track_id_to_idx[matches.iloc[0]['track_id']]
        result_idx = self._search(self.X[qi], n, exclude_idx={qi})
        return self._format(result_idx)

    def recommend_artist(self, artist_name, n=10):
        artist = self._match_artist(artist_name)
        centroid = self._artist_centroids[artist]
        own_tracks = set(self.df.index[self.df['artists'] == artist])
        result_idx = self._search(centroid, n, exclude_idx=own_tracks)
        return artist, self._format(result_idx)

    def recommend_by_mood(self, valence, energy, n=10):
        mood_vec = self.X.mean(axis=0).copy()
        mood_vec[self.feature_cols.index('valence')] = valence
        mood_vec[self.feature_cols.index('energy')] = energy
        return self._format(self._search(mood_vec, n))

    def recommend_genre(self, genre_name, n=10):
        matching_genres = [g for g in self._genre_centroids if genre_name.lower() in g.lower()]
        if not matching_genres:
            raise ValueError(f"No genre found matching '{genre_name}'")
        genre = matching_genres[0]
        centroid = self._genre_centroids[genre]

        genre_idx = self.df.index[self.df['track_genre'] == genre].to_numpy()
        genre_vectors = self.X[genre_idx]
        centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
        vec_norms = genre_vectors / (np.linalg.norm(genre_vectors, axis=1, keepdims=True) + 1e-10)
        sims = vec_norms @ centroid_norm
        order = np.argsort(-sims)[:n]
        result_idx = genre_idx[order].tolist()
        return genre, self._format(result_idx)

    def recommend_album(self, album_name, n=10):
        matches = self.df[self.df['album_name'].str.contains(album_name, case=False, na=False)]
        if matches.empty:
            raise ValueError(f"No album found matching '{album_name}'")
        album_idx = matches.index.to_numpy()
        centroid = self.X[album_idx].mean(axis=0)
        result_idx = self._search(centroid, n, exclude_idx=set(album_idx))
        return matches.iloc[0]['album_name'], self._format(result_idx)

    def recommend_multiple_songs(self, track_names, n=10):
        seed_idx = []
        for name in track_names:
            matches = self.df[self.df['track_name'].str.contains(name, case=False, na=False)]
            if not matches.empty:
                seed_idx.append(self.track_id_to_idx[matches.iloc[0]['track_id']])
        if not seed_idx:
            raise ValueError("None of the provided track names were found")
        centroid = self.X[seed_idx].mean(axis=0)
        result_idx = self._search(centroid, n, exclude_idx=set(seed_idx))
        return self._format(result_idx)

    def recommend_similar_artist(self, artist_name, n=5):
        artist = self._match_artist(artist_name)
        query_centroid = self._artist_centroids[artist].reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_centroid)

        all_artists = list(self._artist_centroids.keys())
        all_centroids = np.ascontiguousarray(
            np.vstack([self._artist_centroids[a] for a in all_artists]).astype('float32'))
        faiss.normalize_L2(all_centroids)

        sims = (all_centroids @ query_centroid.T).flatten()
        order = np.argsort(-sims)
        results = [(all_artists[i], sims[i]) for i in order if all_artists[i] != artist][:n]
        return artist, pd.DataFrame(results, columns=['artist', 'similarity'])

    def recommend_playlist(self, track_names, n=15):
        seed_idx = []
        for name in track_names:
            matches = self.df[self.df['track_name'].str.contains(name, case=False, na=False)]
            if not matches.empty:
                seed_idx.append(self.track_id_to_idx[matches.iloc[0]['track_id']])
        if not seed_idx:
            raise ValueError("None of the provided track names were found")

        per_seed = max(2, n // len(seed_idx))
        collected = []
        seen = set(seed_idx)
        for qi in seed_idx:
            neighbors = self._search(self.X[qi], per_seed, exclude_idx=seen)
            collected.extend(neighbors)
            seen.update(neighbors)
        return self._format(collected[:n])


def main():
    parser = argparse.ArgumentParser(description="Get recommendations from the CLI")
    parser.add_argument("--track", type=str, help="Track name to get recommendations for")
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()

    config = Config("configs/config.yaml")
    rec = SpotifyRecommender(config)

    if args.track:
        print(rec.recommend_song(args.track, n=args.n).to_string(index=False))


if __name__ == "__main__":
    main()