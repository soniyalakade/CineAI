"""
utils/tmdb_api.py
=================
PURPOSE:
  Fetches movie metadata (poster, overview, genres, popularity) from the
  TMDB (The Movie Database) REST API and enriches the in-memory movies
  DataFrame with that data.

HOW TMDB INTEGRATION WORKS:
  1. links.csv maps MovieLens movieId → TMDB movie id.
  2. We call TMDB's GET /movie/{id} endpoint for each movie.
  3. Results are cached in a local dict so we never hit the API twice.
  4. If no API key is set (TMDB_API_KEY is blank), we gracefully fall back
     to a UI-Avatars placeholder poster so the UI still looks good.

POSTER STRATEGY:
  - TMDB returns a poster_path like "/abc123.jpg".
  - Full URL = "https://image.tmdb.org/t/p/w500" + poster_path
  - Fallback  = "https://ui-avatars.com/api/?name=<TITLE>&…"

API RATE LIMITS:
  - TMDB free tier: 50 requests / second.
  - We use a tiny 0.02 s sleep between batch calls as courtesy.
  - For production, implement proper request pooling + retry logic.
"""

import os
import time
import logging
import requests

logger = logging.getLogger(__name__)

TMDB_BASE       = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_BACKDROP   = "https://image.tmdb.org/t/p/w1280"

# In-memory cache: tmdb_id → enrichment dict
_cache: dict[int, dict] = {}


def _get_api_key() -> str:
    """Read TMDB_API_KEY from environment at call time (never at import time)."""
    return os.environ.get("TMDB_API_KEY", "").strip()


def _fallback_poster(title: str) -> str:
    """Generate a stylish letter-avatar poster when TMDB isn't available."""
    initials = "".join(w[0] for w in title.split()[:2]).upper() or "??"
    return (
        f"https://ui-avatars.com/api/"
        f"?name={requests.utils.quote(initials)}"
        f"&size=300&background=1a1a2e&color=e94560"
        f"&bold=true&font-size=0.4"
    )


def fetch_movie_details(tmdb_id: int, title: str = "Movie") -> dict:
    """
    Fetch enrichment data for a single movie from TMDB.
    Returns a dict with: poster_url, backdrop_url, overview, tmdb_rating,
                         tmdb_genres, tmdb_popularity.
    Falls back gracefully if the API call fails.
    """
    if not tmdb_id:
        return _fallback_enrichment(title)

    # Return cached result if available
    if tmdb_id in _cache:
        return _cache[tmdb_id]

    api_key = _get_api_key()
    if not api_key or api_key == "your_tmdb_api_key_here":
        result = _fallback_enrichment(title)
        _cache[tmdb_id] = result
        return result

    try:
        url  = f"{TMDB_BASE}/movie/{tmdb_id}"
        resp = requests.get(url, params={"api_key": api_key}, timeout=5)

        if resp.status_code == 200:
            data       = resp.json()
            poster_path   = data.get("poster_path") or ""
            backdrop_path = data.get("backdrop_path") or ""

            result = {
                "poster_url":    TMDB_IMAGE_BASE + poster_path if poster_path else _fallback_poster(title),
                "backdrop_url":  TMDB_BACKDROP   + backdrop_path if backdrop_path else "",
                "overview":      data.get("overview", ""),
                "tmdb_rating":   data.get("vote_average", 0),
                "tmdb_genres":   "|".join(g["name"] for g in data.get("genres", [])),
                "tmdb_popularity": data.get("popularity", 0),
                "tagline":       data.get("tagline", ""),
                "runtime":       data.get("runtime", 0),
            }
        else:
            logger.warning("TMDB %s returned %d", url, resp.status_code)
            result = _fallback_enrichment(title)

    except Exception as e:
        logger.warning("TMDB fetch failed for id=%s: %s", tmdb_id, e)
        result = _fallback_enrichment(title)

    _cache[tmdb_id] = result
    return result


def fetch_trending_tmdb(media_type: str = "movie", time_window: str = "week") -> list[dict]:
    """
    Fetch trending movies from TMDB's /trending endpoint.
    Returns a list of TMDB movie dicts (not MovieLens enriched).
    Used by the frontend when a TMDB key is available.
    """
    api_key = _get_api_key()
    if not api_key or api_key == "your_tmdb_api_key_here":
        return []

    try:
        url  = f"{TMDB_BASE}/trending/{media_type}/{time_window}"
        resp = requests.get(url, params={"api_key": api_key}, timeout=5)
        if resp.status_code == 200:
            return resp.json().get("results", [])
    except Exception as e:
        logger.warning("TMDB trending fetch failed: %s", e)
    return []


def enrich_movies_df(movies_df, batch_size: int = 50):
    """
    Enrich the movies DataFrame in-place with TMDB data for the first
    `batch_size` movies (sorted by popularity) to avoid long startup times.

    Adds columns: poster_url, backdrop_url, overview, tmdb_rating, tmdb_popularity
    """
    api_key = _get_api_key()

    # Initialise columns with fallback values
    movies_df["poster_url"]      = movies_df.apply(
        lambda r: _fallback_poster(r.get("clean_title", str(r.name))), axis=1
    )
    movies_df["backdrop_url"]    = ""
    movies_df["overview"]        = ""
    movies_df["tmdb_rating"]     = 0.0
    movies_df["tmdb_popularity"] = 0.0

    if not api_key or api_key == "your_tmdb_api_key_here":
        logger.info("No TMDB API key — using placeholder posters.")
        return

    # Only enrich the most popular `batch_size` movies at startup
    top_ids = (
        movies_df.sort_values("popularity", ascending=False)
        .head(batch_size)
        .index.tolist()
    )

    logger.info("Enriching top %d movies from TMDB …", len(top_ids))
    for movie_id in top_ids:
        row     = movies_df.loc[movie_id]
        tmdb_id = row.get("tmdbId")
        title   = row.get("clean_title", "Movie")

        if pd.isna(tmdb_id):
            continue

        details = fetch_movie_details(int(tmdb_id), title)
        movies_df.at[movie_id, "poster_url"]      = details.get("poster_url", "")
        movies_df.at[movie_id, "backdrop_url"]    = details.get("backdrop_url", "")
        movies_df.at[movie_id, "overview"]        = details.get("overview", "")
        movies_df.at[movie_id, "tmdb_rating"]     = details.get("tmdb_rating", 0)
        movies_df.at[movie_id, "tmdb_popularity"] = details.get("tmdb_popularity", 0)

        time.sleep(0.02)   # be polite to the API


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fallback_enrichment(title: str) -> dict:
    return {
        "poster_url":    _fallback_poster(title),
        "backdrop_url":  "",
        "overview":      "",
        "tmdb_rating":   0,
        "tmdb_genres":   "",
        "tmdb_popularity": 0,
        "tagline":       "",
        "runtime":       0,
    }


# Add missing import for pandas type hints
try:
    import pandas as pd
except ImportError:
    pass
