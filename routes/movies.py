"""
routes/movies.py
================
PURPOSE: REST endpoints for browsing, searching, and viewing movies.

DATA FLOW:
  Request → route function
          → dataset_loader (pandas DataFrame lookup)
          → [tmdb_api enrichment if needed]
          → [DB for user-specific state: rating, watchlist]
          → JSON response

All endpoints return data from the in-memory pandas DataFrame (fast O(1)
lookups). The DB is only queried for user-specific state (ratings, watchlist).
"""

from flask import Blueprint, request, jsonify, session
from utils.dataset_loader import (
    get_movies_by_ids, search_movies, get_trending,
    get_movies_by_genre, get_movie_by_id,
)
from utils.helpers    import success, error, paginate
from models.database  import (
    get_user_rating, get_movie_reviews, in_watchlist, record_view,
)
from routes.auth      import get_current_user

movies_bp = Blueprint("movies", __name__, url_prefix="/api/movies")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _enrich(movie: dict, user_id: int | None = None) -> dict:
    """
    Add a poster_url fallback and optionally the user's own rating + watchlist
    status so the frontend can show stars / bookmark icon immediately.
    """
    if not movie.get("poster_url"):
        initials = "".join(w[0] for w in movie["title"].split()[:2])[:2].upper()
        movie["poster_url"] = (
            f"https://ui-avatars.com/api/?name={initials}"
            f"&size=300&background=1a1a2e&color=e94560&bold=true"
        )
    if user_id:
        ur = get_user_rating(user_id, movie["id"])
        movie["my_rating"] = ur["rating"] if ur else None
        movie["my_review"] = ur["review"] if ur else ""
        movie["in_watchlist"] = in_watchlist(user_id, movie["id"])
    return movie


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@movies_bp.route("", methods=["GET"])
def list_movies():
    """
    GET /api/movies?q=<query>&page=1&per_page=20
    Search movies by title (case-insensitive substring match).
    If no query, returns all movies sorted by popularity.
    """
    q        = request.args.get("q", "").strip()
    page     = max(1, int(request.args.get("page",     1)))
    per_page = min(50, int(request.args.get("per_page", 20)))

    user   = get_current_user()
    uid    = user["id"] if user else None

    if q:
        movies = search_movies(q, top_n=100)
    else:
        # Return all movies sorted by popularity (from dataset_loader cache)
        from utils.dataset_loader import get_movies_df
        df  = get_movies_df()
        top = df.sort_values("popularity", ascending=False).head(200)
        from utils.dataset_loader import _row_to_dict
        movies = [_row_to_dict(mid, row) for mid, row in top.iterrows()]

    movies = [_enrich(m, uid) for m in movies]
    paged  = paginate(movies, page, per_page)

    return success(paged)


@movies_bp.route("/trending", methods=["GET"])
def trending():
    """GET /api/movies/trending — top 20 movies by Bayesian score."""
    user   = get_current_user()
    uid    = user["id"] if user else None
    movies = [_enrich(m, uid) for m in get_trending(top_n=24)]
    return success({"movies": movies})


@movies_bp.route("/genre/<genre>", methods=["GET"])
def by_genre(genre: str):
    """GET /api/movies/genre/<genre> — top movies for a genre."""
    user   = get_current_user()
    uid    = user["id"] if user else None
    movies = [_enrich(m, uid) for m in get_movies_by_genre(genre, top_n=20)]
    return success({"movies": movies, "genre": genre})


@movies_bp.route("/<int:movie_id>", methods=["GET"])
def movie_detail(movie_id: int):
    """
    GET /api/movies/<id>
    Returns full movie detail including:
      - TMDB-enriched metadata (poster, overview, etc.)
      - User's own rating + watchlist status (if logged in)
      - Public reviews
      - Lazy-fetched TMDB enrichment for this specific movie
    """
    movie = get_movie_by_id(movie_id)
    if not movie:
        return error("Movie not found.", 404)

    user = get_current_user()
    uid  = user["id"] if user else None

    # Record view history for logged-in users
    if uid:
        record_view(uid, movie_id)

    # Lazy-fetch TMDB details for this movie if not yet enriched
    if not movie.get("overview") and movie.get("tmdb_id"):
        from utils.tmdb_api import fetch_movie_details
        details = fetch_movie_details(movie["tmdb_id"], movie["title"])
        movie.update({
            k: v for k, v in details.items()
            if k in ("overview", "poster_url", "backdrop_url",
                     "tmdb_rating", "tagline", "runtime")
        })

    # Attach user-specific data
    movie = _enrich(movie, uid)

    # Attach public reviews
    movie["reviews"] = get_movie_reviews(movie_id)

    return success({"movie": movie})


@movies_bp.route("/<int:movie_id>/rate", methods=["POST"])
def rate_movie(movie_id: int):
    """
    POST /api/movies/<id>/rate
    Body: { rating: float (0.5–5.0), review: str (optional) }
    Requires login.
    """
    user = get_current_user()
    if not user:
        return error("Login required.", 401)

    movie = get_movie_by_id(movie_id)
    if not movie:
        return error("Movie not found.", 404)

    data   = request.get_json(silent=True) or {}
    from utils.helpers import validate_rating
    rating = validate_rating(data.get("rating"))
    if rating is None:
        return error("Rating must be between 0.5 and 5.0.")

    review = str(data.get("review", "")).strip()[:1000]

    from models.database import upsert_rating
    upsert_rating(user["id"], movie_id, rating, review)

    # Trigger collaborative model rebuild (async in production; synchronous here)
    _rebuild_collab_async()

    return success({"rating": rating}, message="Rating saved.")


@movies_bp.route("/<int:movie_id>/similar", methods=["GET"])
def similar_movies(movie_id: int):
    """
    GET /api/movies/<id>/similar
    Returns up to 10 content-based similar movies.
    """
    from models.recommender import content_based_recommendations
    from utils.dataset_loader import get_movies_by_ids

    if not get_movie_by_id(movie_id):
        return error("Movie not found.", 404)

    user = get_current_user()
    uid  = user["id"] if user else None

    sim = content_based_recommendations(movie_id, top_n=10)
    if not sim:
        # Fallback: same genre
        m  = get_movie_by_id(movie_id)
        g  = (m["genres"] or "").split("|")[0]
        movies = get_movies_by_genre(g, top_n=10)
        movies = [mv for mv in movies if mv["id"] != movie_id][:10]
    else:
        ids    = [mid for mid, _ in sim]
        movies = get_movies_by_ids(ids)

    movies = [_enrich(m, uid) for m in movies]
    return success({"movies": movies})


# ─────────────────────────────────────────────────────────────────────────────
# Internal: rebuild collaborative model after new ratings
# ─────────────────────────────────────────────────────────────────────────────

def _rebuild_collab_async():
    """
    Re-fit the collaborative model with the latest ratings from the DB.
    In production this would run in a background thread / Celery task.
    Here we do it synchronously (fast for small datasets).
    """
    try:
        from models.database  import get_all_ratings_for_ml
        from models.recommender import build_collab_model
        ratings = get_all_ratings_for_ml()
        build_collab_model(ratings)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning("Collab rebuild failed: %s", e)
