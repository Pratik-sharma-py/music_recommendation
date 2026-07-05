"""
app.py
================================================================
Single-file Streamlit application wrapping the entire Chapter 1-16
recommendation engine into one deployable website. Run locally with:

    streamlit run app.py

Deploy for free on Streamlit Community Cloud by pointing it at this
file in your GitHub repo -- no separate server/API/Docker needed for
a demo deployment (see deployment notes at the bottom of this file).
================================================================
"""

import sys
import streamlit as st
import pandas as pd

sys.path.insert(0, ".")
from src.config.loader import Config
from src.inference.predict import SpotifyRecommender

st.set_page_config(page_title="Spotify Content-Based Recommender", page_icon="🎵", layout="wide")


# ── Load the engine ONCE, cached across all user sessions ───────
# st.cache_resource is Streamlit's equivalent of loading a model at
# service startup (Chapter 16) rather than reloading it per interaction.
@st.cache_resource
def load_engine():
    config = Config("configs/config.yaml")
    return SpotifyRecommender(config)


try:
    rec = load_engine()
except FileNotFoundError as e:
    st.error(
        f"Could not load the recommender engine: {e}\n\n"
        "Make sure you've run `python -m src.features.build_features` "
        "and `python -m src.indexing.build_index` first."
    )
    st.stop()


st.title("🎵 Spotify Content-Based Recommender")
st.caption(f"Built on {len(rec.df):,} tracks · {len(rec._genre_centroids)} genres · "
           f"{len(rec._artist_centroids):,} artists")

tab_song, tab_artist, tab_genre, tab_mood, tab_playlist, tab_similar_artist = st.tabs(
    ["🎧 By Song", "🎤 By Artist", "🏷️ By Genre", "😊 By Mood", "📃 Playlist", "👥 Similar Artists"]
)

with tab_song:
    st.subheader("Find songs that sound like a track you know")
    col1, col2, col3 = st.columns([3, 2, 1])
    track_name = col1.text_input("Track name", placeholder="e.g. Blinding Lights", key="song_input")
    artist_hint = col2.text_input("Artist hint (optional, disambiguates)", key="song_artist_hint")
    n = col3.number_input("Count", min_value=1, max_value=30, value=10, key="song_n")

    if st.button("Get Recommendations", key="song_btn"):
        if not track_name:
            st.warning("Enter a track name first.")
        else:
            try:
                result = rec.recommend_song(track_name, n=n, artist_hint=artist_hint or None)
                st.dataframe(result, use_container_width=True)
            except ValueError as e:
                st.error(str(e))

with tab_artist:
    st.subheader("Find songs that sound like an artist's overall style")
    col1, col2 = st.columns([4, 1])
    artist_name = col1.text_input("Artist name", placeholder="e.g. Zedd", key="artist_input")
    n_artist = col2.number_input("Count", min_value=1, max_value=30, value=10, key="artist_n")

    if st.button("Get Recommendations", key="artist_btn"):
        if not artist_name:
            st.warning("Enter an artist name first.")
        else:
            try:
                matched, result = rec.recommend_artist(artist_name, n=n_artist)
                st.success(f"Matched artist: **{matched}**")
                st.dataframe(result, use_container_width=True)
            except ValueError as e:
                st.error(str(e))

with tab_genre:
    st.subheader("Explore the most representative tracks in a genre")
    col1, col2 = st.columns([4, 1])
    genre_options = sorted(rec._genre_centroids.keys())
    genre_name = col1.selectbox("Genre", genre_options, key="genre_select")
    n_genre = col2.number_input("Count", min_value=1, max_value=30, value=10, key="genre_n")

    if st.button("Get Recommendations", key="genre_btn"):
        try:
            matched, result = rec.recommend_genre(genre_name, n=n_genre)
            st.dataframe(result, use_container_width=True)
        except ValueError as e:
            st.error(str(e))

with tab_mood:
    st.subheader("Find tracks matching a mood")
    col1, col2 = st.columns(2)
    valence = col1.slider("Valence (sad → happy)", 0.0, 1.0, 0.7, 0.05)
    energy = col2.slider("Energy (calm → intense)", 0.0, 1.0, 0.7, 0.05)
    n_mood = st.number_input("Count", min_value=1, max_value=30, value=10, key="mood_n")

    if st.button("Get Recommendations", key="mood_btn"):
        result = rec.recommend_by_mood(valence=valence, energy=energy, n=n_mood)
        st.dataframe(result, use_container_width=True)

with tab_playlist:
    st.subheader("Build an extended playlist from a few seed songs")
    seeds_raw = st.text_area(
        "Seed track names (one per line)",
        placeholder="Blinding Lights\nEmpty Love",
        key="playlist_input"
    )
    n_playlist = st.number_input("Playlist length", min_value=5, max_value=50, value=15, key="playlist_n")

    if st.button("Build Playlist", key="playlist_btn"):
        seed_names = [s.strip() for s in seeds_raw.split("\n") if s.strip()]
        if not seed_names:
            st.warning("Enter at least one seed track.")
        else:
            try:
                result = rec.recommend_playlist(seed_names, n=n_playlist)
                st.dataframe(result, use_container_width=True)
            except ValueError as e:
                st.error(str(e))

with tab_similar_artist:
    st.subheader("Find artists with a similar overall sound (not songs -- artists)")
    col1, col2 = st.columns([4, 1])
    artist_name2 = col1.text_input("Artist name", placeholder="e.g. Zedd", key="sim_artist_input")
    n_sim = col2.number_input("Count", min_value=1, max_value=20, value=5, key="sim_artist_n")

    if st.button("Find Similar Artists", key="sim_artist_btn"):
        if not artist_name2:
            st.warning("Enter an artist name first.")
        else:
            try:
                matched, result = rec.recommend_similar_artist(artist_name2, n=n_sim)
                st.success(f"Matched artist: **{matched}**")
                st.dataframe(result, use_container_width=True)
            except ValueError as e:
                st.error(str(e))

st.divider()
with st.expander("⚠️ Known limitations (Chapter 14 )"):
    st.markdown("""
    - **~7% cross-ID duplicate content**: the same song can appear multiple times under
      different `track_id`s, so you may occasionally see a near-identical result twice.
    - **Modest indirect popularity bias** (r≈0.37) survives despite `popularity` being
      excluded from the similarity vector.
    - **Low catalog coverage**: only a small fraction of the full catalog surfaces across
      typical queries -- this system favors precision over exploration.
    - **Content-based only**: recommendations reflect audio similarity, not what real
      listeners actually enjoyed together (no user interaction data exists in this dataset).
    """)


# ================================================================
# DEPLOYMENT NOTES
# ================================================================
# Option 1 -- Streamlit Community Cloud (free, easiest):
#   1. Push this repo to GitHub (data/processed/*.csv must be included
#      or regenerated via a build step, since Streamlit Cloud won't
#      run your indexing pipeline for you).
#   2. Go to share.streamlit.io, connect your GitHub repo, point it
#      at app.py. Done -- you get a public URL.
#
# Option 2 -- Docker (matches this project's existing Dockerfile):
#   Add a second Dockerfile (Dockerfile.streamlit) with:
#     CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
#   Then deploy the container to Render, Railway, Fly.io, or any
#   platform that runs a Docker image and exposes a port.
#
# Option 3 -- Hugging Face Spaces (free, ML-community-focused):
#   Create a new Space, choose "Streamlit" as the SDK, push this repo.
# ================================================================