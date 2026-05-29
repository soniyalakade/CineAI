"""
utils/dataset_loader.py
=======================
PURPOSE:
  Loads the MovieLens dataset files (movies.csv, ratings.csv, links.csv,
  tags.csv) from the datasets/ directory into Pandas DataFrames, cleans
  them, and provides a single function that the rest of the app calls.

HOW MOVIELENS WORKS:
  - movies.csv   : movieId, title (with year), pipe-separated genres
  - ratings.csv  : userId, movieId, rating (0.5–5.0), unix timestamp
  - links.csv    : movieId → imdbId, tmdbId  (bridges to TMDB API)
  - tags.csv     : userId, movieId, free-text tag, timestamp

SCALABILITY NOTES:
  - DataFrames are loaded once at startup and cached in module-level variables.
  - Downstream ML code works with these DataFrames directly; no re-reads.
  - For very large datasets (25M ratings), replace pandas with chunk-based
    reading or switch to sqlite3 bulk import.
"""

import os
import re
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

# ── Module-level cache (populated by load_datasets once) ─────────────────────
_movies_df:   pd.DataFrame | None = None
_ratings_df:  pd.DataFrame | None = None
_links_df:    pd.DataFrame | None = None
_tags_df:     pd.DataFrame | None = None

DATASETS_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets")


def _csv_path(name: str) -> str:
    return os.path.join(DATASETS_DIR, name)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_datasets(force_reload: bool = False) -> dict:
    """
    Load all four MovieLens CSV files into Pandas DataFrames.
    Results are cached; subsequent calls return instantly.

    Returns a dict with keys: movies, ratings, links, tags
    """
    global _movies_df, _ratings_df, _links_df, _tags_df

    if not force_reload and _movies_df is not None:
        return _get_cache()

    logger.info("Loading MovieLens datasets from %s …", DATASETS_DIR)

    # ── movies.csv ───────────────────────────────────────────────────────────
    movies = pd.read_csv(_csv_path("movies.csv"), dtype={"movieId": int})

    # Extract release year from title: "Inception (2010)" → 2010
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)$").astype(float)

    # Clean title: remove year suffix
    movies["clean_title"] = movies["title"].str.replace(r"\s*\(\d{4}\)$", "", regex=True).str.strip()

    # Build a flat genre list (used for content-based soup)
    movies["genre_list"] = movies["genres"].apply(
        lambda g: g.replace("|", " ") if g != "(no genres listed)" else ""
    )

    # Drop duplicates on movieId (keep first)
    movies = movies.drop_duplicates(subset="movieId").reset_index(drop=True)

    # ── ratings.csv ──────────────────────────────────────────────────────────
    ratings = pd.read_csv(_csv_path("ratings.csv"), dtype={"userId": int, "movieId": int})

    # Keep only ratings for movies we have metadata for
    valid_ids = set(movies["movieId"])
    ratings   = ratings[ratings["movieId"].isin(valid_ids)].copy()

    # Compute per-movie aggregate stats
    movie_stats = (
        ratings.groupby("movieId")["rating"]
        .agg(avg_rating="mean", num_ratings="count")
        .reset_index()
    )
    movie_stats["avg_rating"] = movie_stats["avg_rating"].round(2)

    # Merge stats back into movies
    movies = movies.merge(movie_stats, on="movieId", how="left")
    movies["avg_rating"]  = movies["avg_rating"].fillna(0.0)
    movies["num_ratings"] = movies["num_ratings"].fillna(0).astype(int)

    # Normalised popularity score (0–1) for hybrid recommendation
    max_pop  = movies["num_ratings"].max() or 1
    movies["popularity"] = (movies["num_ratings"] / max_pop).round(4)

    # ── links.csv ────────────────────────────────────────────────────────────
    links = pd.read_csv(_csv_path("links.csv"), dtype={"movieId": int})
    # tmdbId may be float (NaN) in raw file — keep as nullable int
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce")

    # ── tags.csv ─────────────────────────────────────────────────────────────
    tags = pd.read_csv(_csv_path("tags.csv"), dtype={"userId": int, "movieId": int})
    tags["tag"] = tags["tag"].fillna("").str.lower()

    # Aggregate tags per movie into a single string (used in TF-IDF soup)
    tag_agg = (
        tags.groupby("movieId")["tag"]
        .apply(lambda t: " ".join(t.unique()[:20]))  # cap at 20 unique tags
        .reset_index()
        .rename(columns={"tag": "tags_str"})
    )

    # Merge tags into movies
    movies = movies.merge(tag_agg, on="movieId", how="left")
    movies["tags_str"] = movies["tags_str"].fillna("")

    # Build the content "soup" = genres + tags (used by TF-IDF)
    movies["soup"] = (
        movies["genre_list"].str.lower() + " " +
        movies["tags_str"]
    ).str.strip()

    # ── Merge TMDB ids ────────────────────────────────────────────────────────
    movies = movies.merge(
        links[["movieId", "tmdbId"]],
        on="movieId", how="left"
    )

    # Set integer index keyed on movieId for O(1) lookup
    movies = movies.set_index("movieId")

    # ── Cache ─────────────────────────────────────────────────────────────────
    _movies_df  = movies
    _ratings_df = ratings
    _links_df   = links
    _tags_df    = tags

    logger.info(
        "Datasets loaded: %d movies, %d ratings, %d users",
        len(_movies_df),
        len(_ratings_df),
        _ratings_df["userId"].nunique(),
    )
    return _get_cache()


def _get_cache() -> dict:
    return {
        "movies":  _movies_df,
        "ratings": _ratings_df,
        "links":   _links_df,
        "tags":    _tags_df,
    }


def get_movies_df() -> pd.DataFrame:
    """Return movies DataFrame, loading if necessary."""
    if _movies_df is None:
        load_datasets()
    return _movies_df


def get_ratings_df() -> pd.DataFrame:
    if _ratings_df is None:
        load_datasets()
    return _ratings_df


def get_movie_by_id(movie_id: int) -> dict | None:
    """Return a single movie as a dict, or None if not found."""
    df = get_movies_df()
    if movie_id not in df.index:
        return None
    row = df.loc[movie_id]
    return _row_to_dict(movie_id, row)


def search_movies(query: str, top_n: int = 20) -> list[dict]:
    """Case-insensitive title search, returns list of movie dicts."""
    df    = get_movies_df()
    mask  = df["clean_title"].str.contains(query, case=False, na=False, regex=False)
    hits  = df[mask].sort_values("popularity", ascending=False).head(top_n)
    return [_row_to_dict(mid, row) for mid, row in hits.iterrows()]


def get_trending(top_n: int = 20) -> list[dict]:
    """Return top movies by weighted score (rating × popularity)."""
    df = get_movies_df()
    # Bayesian-inspired score: penalise movies with very few ratings
    m  = df["num_ratings"].quantile(0.25)   # minimum vote threshold
    C  = df["avg_rating"].mean()             # mean rating across all movies
    df_valid = df[df["num_ratings"] >= 1].copy()
    df_valid["trend_score"] = (
        (df_valid["num_ratings"] / (df_valid["num_ratings"] + m)) * df_valid["avg_rating"] +
        (m / (df_valid["num_ratings"] + m)) * C
    )
    top = df_valid.sort_values("trend_score", ascending=False).head(top_n)
    return [_row_to_dict(mid, row) for mid, row in top.iterrows()]


def get_movies_by_genre(genre: str, top_n: int = 20) -> list[dict]:
    """Filter movies by genre (case-insensitive partial match)."""
    df   = get_movies_df()
    mask = df["genres"].str.contains(genre, case=False, na=False)
    hits = df[mask].sort_values("avg_rating", ascending=False).head(top_n)
    return [_row_to_dict(mid, row) for mid, row in hits.iterrows()]


def get_movies_by_ids(movie_ids: list[int]) -> list[dict]:
    """Return a list of movie dicts for the given IDs (preserving order)."""
    df  = get_movies_df()
    out = []
    for mid in movie_ids:
        if mid in df.index:
            out.append(_row_to_dict(mid, df.loc[mid]))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _row_to_dict(movie_id: int, row) -> dict:
    """Convert a DataFrame row to a serialisable dict."""
    return {
        "id":          int(movie_id),
        "tmdb_id":     int(row["tmdbId"]) if not pd.isna(row.get("tmdbId", float("nan"))) else None,
        "title":       str(row.get("clean_title", row.get("title", ""))),
        "full_title":  str(row.get("title", "")),
        "genres":      str(row.get("genres", "")),
        "genre_list":  str(row.get("genre_list", "")),
        "year":        int(row["year"]) if not pd.isna(row.get("year", float("nan"))) else None,
        "avg_rating":  float(row.get("avg_rating", 0)),
        "num_ratings": int(row.get("num_ratings", 0)),
        "popularity":  float(row.get("popularity", 0)),
        "soup":        str(row.get("soup", "")),
        # TMDB-enriched fields (populated by tmdb_api.py if API key is set)
        "overview":    str(row.get("overview", "")),
        "poster_url":  str(row.get("poster_url", "")),
        "backdrop_url":str(row.get("backdrop_url", "")),
        "tmdb_rating": float(row.get("tmdb_rating", 0)),
    }
