"""
api_service.py
================================================================
Chapter 16: the serving layer from the architecture diagram, built
for real. Wraps the recommender engine (Chapters 7-12) behind a
proper HTTP API, with a Redis cache in front of the FAISS search --
exactly the "cache hit / cache miss" fork shown in the diagram.
================================================================
"""

import json
import time
import redis
import numpy as np
import pandas as pd
import faiss
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Spotify Content-Based Recommender API")

# ── Redis connection -- the distributed cache layer ─────────────
cache = redis.Redis(host='localhost', port=6379, decode_responses=True)
CACHE_TTL_SECONDS = 3600   # cached entries expire after 1 hour -- stale data eventually clears

# ── Load the engine ONCE at service startup, not per-request ────
fm = pd.read_csv('/mnt/user-data/outputs/data/processed/feature_matrix.csv')
df = pd.read_csv('/mnt/user-data/outputs/data/processed/dataset_clean.csv')
feature_cols = [c for c in fm.columns if c != 'track_id']
X = np.ascontiguousarray(fm[feature_cols].values.astype('float32'))
faiss.normalize_L2(X)
index = faiss.IndexFlatIP(X.shape[1])
index.add(X)
track_id_to_idx = {tid: i for i, tid in enumerate(fm['track_id'].values)}


class RecommendationRequest(BaseModel):
    track_name: str
    n: int = 10


class TrackResult(BaseModel):
    track_name: str
    artists: str
    track_genre: str
    popularity: int


class RecommendationResponse(BaseModel):
    query_track: str
    results: list[TrackResult]
    served_from_cache: bool
    latency_ms: float


@app.get("/health")
def health_check():
    """Standard API design pattern: load balancers ping this to know if a
    service instance is alive before routing real traffic to it."""
    try:
        cache.ping()
        return {"status": "healthy", "redis": "connected", "catalog_size": len(df)}
    except redis.ConnectionError:
        raise HTTPException(status_code=503, detail="Redis unavailable")


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(request: RecommendationRequest):
    t0 = time.time()
    cache_key = f"rec:{request.track_name.lower()}:{request.n}"

    # ── Cache check first -- exactly the diagram's "cache hit" path ──
    cached = cache.get(cache_key)
    if cached:
        results = json.loads(cached)
        latency = (time.time() - t0) * 1000
        return RecommendationResponse(
            query_track=request.track_name, results=results,
            served_from_cache=True, latency_ms=round(latency, 3)
        )

    # ── Cache miss -- fall through to real FAISS search ──────────
    matches = df[df['track_name'].str.contains(request.track_name, case=False, na=False)]
    if matches.empty:
        raise HTTPException(status_code=404, detail=f"No track found matching '{request.track_name}'")

    qi = track_id_to_idx[matches.iloc[0]['track_id']]
    query_vec = np.ascontiguousarray(X[qi:qi+1])
    _, idx = index.search(query_vec, request.n + 1)
    result_idx = [i for i in idx[0] if i != qi][:request.n]

    results = df.iloc[result_idx][['track_name', 'artists', 'track_genre', 'popularity']].to_dict('records')

    # Store in cache for next time -- with a TTL so it eventually refreshes
    cache.setex(cache_key, CACHE_TTL_SECONDS, json.dumps(results))

    latency = (time.time() - t0) * 1000
    return RecommendationResponse(
        query_track=request.track_name, results=results,
        served_from_cache=False, latency_ms=round(latency, 3)
    )