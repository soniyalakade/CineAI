"""
routes/recommendations.py
==========================
PURPOSE:
  Endpoints for personalised AI recommendations, watchlist CRUD,
  recently-viewed history, and the AI chatbot assistant.

DATA FLOW — Personalised Recommendations:
  1. Get logged-in user_id from session.
  2. Look up their top-rated movie → use as content-based seed.
  3. Collect IDs they've already rated (exclude from recs).
  4. Call hybrid_recommendations(user_id, seed_movie_id, exclude).
  5. Fetch full movie dicts, attach explanation strings, return JSON.
"""

import os
import logging

from flask import Blueprint, request, jsonify, session

from models.recommender   import hybrid_recommendations, generate_explanation
from models.database      import (
    get_user_top_rated, get_all_ratings_for_ml,
    get_user_ratings,
    add_to_watchlist, remove_from_watchlist,
    get_watchlist_ids, in_watchlist,
    get_view_history_ids,
)
from utils.dataset_loader import (
    get_movie_by_id, get_movies_by_ids, get_trending, get_movies_by_genre,
    get_movies_df,
)
from utils.helpers        import success, error
from routes.auth          import get_current_user

logger = logging.getLogger(__name__)
rec_bp = Blueprint("recommendations", __name__, url_prefix="/api")


# ─────────────────────────────────────────────────────────────────────────────
# Helper — add poster fallback + user-specific fields
# ─────────────────────────────────────────────────────────────────────────────

def _enrich(movie: dict, uid: int | None = None) -> dict:
    if not movie.get("poster_url"):
        initials = "".join(w[0] for w in movie["title"].split()[:2])[:2].upper()
        movie["poster_url"] = (
            f"https://ui-avatars.com/api/?name={initials}"
            f"&size=300&background=1a1a2e&color=e94560&bold=true"
        )
    return movie


# ─────────────────────────────────────────────────────────────────────────────
# Personalised Recommendations
# ─────────────────────────────────────────────────────────────────────────────

@rec_bp.route("/recommendations", methods=["GET"])
def get_recommendations():
    """
    GET /api/recommendations
    Returns up to 10 personalised movie recommendations for the
    logged-in user, with human-readable explanations.

    Requires: logged in.

    Algorithm:
      1. Find user's top-rated movie → content-based seed.
      2. Collect all rated movie IDs → exclude from results.
      3. Call hybrid_recommendations (content + collab + popularity).
      4. For each result, generate explanation string.
      5. Return enriched movie list.
    """
    user = get_current_user()
    if not user:
        return error("Login required.", 401)

    uid = user["id"]

    # ── Seed movie for content-based component ────────────────────────────
    top_rated = get_user_top_rated(uid, n=1)
    seed_id   = top_rated[0]["movie_id"] if top_rated else None
    seed_movie = get_movie_by_id(seed_id) if seed_id else None

    # ── Movies to exclude (already rated) ────────────────────────────────
    my_ratings  = get_user_ratings(uid)
    exclude_ids = {r["movie_id"] for r in my_ratings}

    # ── Run hybrid recommender ────────────────────────────────────────────
    raw_recs = hybrid_recommendations(
        user_id=uid,
        seed_movie_id=seed_id,
        top_n=10,
        exclude_ids=exclude_ids,
    )

    # ── Build response ────────────────────────────────────────────────────
    results = []
    for mid, score, hint in raw_recs:
        movie = get_movie_by_id(mid)
        if not movie:
            continue

        # Generate explanation
        shared_genres = []
        if seed_movie:
            src_genres = set(seed_movie["genres"].split("|"))
            tgt_genres = set(movie["genres"].split("|"))
            shared_genres = list(src_genres & tgt_genres)

        explanation = generate_explanation(
            hint=hint,
            target_movie_title=movie["title"],
            source_movie_title=seed_movie["title"] if seed_movie else None,
            shared_genres=shared_genres,
        )

        movie = _enrich(movie, uid)
        movie["explanation"] = explanation
        movie["score"]       = round(score, 4)
        results.append(movie)

    # ── Cold-start fallback ───────────────────────────────────────────────
    if not results:
        trending = get_trending(top_n=10)
        results  = [_enrich(m, uid) for m in trending]
        for m in results:
            m["explanation"] = f"\"{m['title']}\" is trending — a great place to start!"
            m["score"] = m.get("popularity", 0)

    return success({
        "recommendations": results,
        "count":           len(results),
        "seed_title":      seed_movie["title"] if seed_movie else None,
    })


# ─────────────────────────────────────────────────────────────────────────────
# Watchlist CRUD
# ─────────────────────────────────────────────────────────────────────────────

@rec_bp.route("/watchlist", methods=["GET"])
def get_watchlist():
    """GET /api/watchlist — return all watchlisted movies."""
    user = get_current_user()
    if not user:
        return error("Login required.", 401)

    ids    = get_watchlist_ids(user["id"])
    movies = [_enrich(m, user["id"]) for m in get_movies_by_ids(ids) if m]
    return success({"watchlist": movies, "count": len(movies)})


@rec_bp.route("/watchlist/<int:movie_id>", methods=["POST"])
def add_watchlist(movie_id: int):
    """POST /api/watchlist/<id> — add to watchlist."""
    user = get_current_user()
    if not user:
        return error("Login required.", 401)

    if not get_movie_by_id(movie_id):
        return error("Movie not found.", 404)

    added = add_to_watchlist(user["id"], movie_id)
    msg   = "Added to watchlist." if added else "Already in watchlist."
    return success(message=msg, status=201 if added else 200)


@rec_bp.route("/watchlist/<int:movie_id>", methods=["DELETE"])
def del_watchlist(movie_id: int):
    """DELETE /api/watchlist/<id> — remove from watchlist."""
    user = get_current_user()
    if not user:
        return error("Login required.", 401)

    removed = remove_from_watchlist(user["id"], movie_id)
    if not removed:
        return error("Not in watchlist.", 404)
    return success(message="Removed from watchlist.")


# ─────────────────────────────────────────────────────────────────────────────
# View History
# ─────────────────────────────────────────────────────────────────────────────

@rec_bp.route("/history", methods=["GET"])
def get_history():
    """GET /api/history — recently viewed movies (most recent first)."""
    user = get_current_user()
    if not user:
        return error("Login required.", 401)

    ids    = get_view_history_ids(user["id"], limit=12)
    movies = [_enrich(m, user["id"]) for m in get_movies_by_ids(ids) if m]
    return success({"history": movies, "count": len(movies)})


# ─────────────────────────────────────────────────────────────────────────────
# AI Chatbot
# ─────────────────────────────────────────────────────────────────────────────

@rec_bp.route("/chat", methods=["POST"])
def chat():
    """
    POST /api/chat
    Body: { message: str }

    A rule-based NLP assistant that:
      1. Detects genre intent ("I want a thriller")
      2. Detects mood intent ("I'm feeling adventurous")
      3. Detects specific queries ("movies like Inception")
      4. Detects trending/popular requests
      5. Falls back to help text

    For production, replace the rule engine with an LLM API call
    (e.g. claude-sonnet-4 with a system prompt about your movie catalog).
    """
    data    = request.get_json(silent=True) or {}
    message = data.get("message", "").lower().strip()

    if not message:
        return error("Message is required.")

    # ── Genre intent map ─────────────────────────────────────────────────
    GENRE_MAP = {
        "action":    ["action","fight","battle","explosive","combat","war"],
        "comedy":    ["comedy","funny","laugh","hilarious","humor","comic"],
        "drama":     ["drama","emotional","moving","powerful","intense"],
        "horror":    ["horror","scary","terrifying","ghost","monster","creepy"],
        "romance":   ["romance","romantic","love","relationship","date night"],
        "sci-fi":    ["sci-fi","science fiction","space","future","robot","alien"],
        "thriller":  ["thriller","suspense","mystery","twist","tense"],
        "animation": ["animation","animated","cartoon","pixar","anime","disney"],
        "fantasy":   ["fantasy","magic","dragon","wizard","mythical","epic"],
        "adventure": ["adventure","explore","journey","quest","expedition"],
        "crime":     ["crime","detective","heist","gangster","murder","noir"],
        "musical":   ["musical","music","singing","songs","soundtrack"],
        "western":   ["western","cowboy","frontier","gunfight"],
        "history":   ["history","historical","period","true story","biography"],
        "children":  ["kids","children","family","wholesome"],
    }

    MOOD_MAP = {
        "Sci-Fi":    ["bored","mind-blowing","thought-provoking","intelligent","complex"],
        "Comedy":    ["happy","cheer","fun","light","relax","chill"],
        "Thriller":  ["edge","tension","suspense","nervous","excited"],
        "Romance":   ["romantic","cozy","warm","heartwarming","date"],
        "Horror":    ["dark","frightened","brave","adrenaline","creepy"],
        "Adventure": ["adventurous","inspired","motivated","exciting"],
        "Drama":     ["sad","emotional","cry","feel","deep"],
    }

    detected_genre = None
    for genre, keywords in GENRE_MAP.items():
        if any(kw in message for kw in keywords):
            detected_genre = genre
            break

    if not detected_genre:
        for genre, mood_words in MOOD_MAP.items():
            if any(w in message for w in mood_words):
                detected_genre = genre
                break

    movies  = []
    reply   = ""

    if detected_genre:
        genre_movies = get_movies_by_genre(detected_genre, top_n=5)
        movies = [_enrich(m) for m in genre_movies]
        reply  = f"Here are some great {detected_genre.title()} picks for you! 🎬"

    elif any(w in message for w in ["popular","trending","best","top","hot","new"]):
        trending = get_trending(top_n=5)
        movies   = [_enrich(m) for m in trending]
        reply    = "🔥 Here are the most popular movies right now!"

    elif "like" in message:
        # "movies like Inception" — extract title after "like"
        idx   = message.index("like")
        title = message[idx + 5:].strip().title()
        found = _search_movie_title(title)
        if found:
            from models.recommender import content_based_recommendations
            sim = content_based_recommendations(found["id"], top_n=5)
            ids = [mid for mid, _ in sim]
            movies = [_enrich(m) for m in get_movies_by_ids(ids)]
            reply  = f"Because you liked \"{found['title']}\", try these! 🎥"
        else:
            reply = f"I couldn't find \"{title}\" in our database. Try another title!"

    else:
        reply = (
            "I can recommend movies! Try asking:\n"
            "• \"I want an action movie\"\n"
            "• \"Something funny to watch\"\n"
            "• \"Show me trending movies\"\n"
            "• \"Movies like Inception\"\n"
            "• \"I'm feeling adventurous\""
        )

    return success({"reply": reply, "movies": movies})


def _search_movie_title(title: str) -> dict | None:
    from utils.dataset_loader import search_movies
    results = search_movies(title, top_n=1)
    return results[0] if results else None
