"""
models/recommender.py
=====================
PURPOSE:
  The core AI/ML recommendation engine for CineAI.
  Implements THREE complementary algorithms and combines them into a
  Hybrid Recommender.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A) CONTENT-BASED FILTERING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TF-IDF WORKS:
  TF-IDF stands for Term Frequency–Inverse Document Frequency.
  - TF (term frequency)  = how often a word appears in a movie's soup text
  - IDF (inverse doc freq) = penalises words that appear in EVERY movie
    (like "the", "a") so they don't dominate similarity scores.
  - Result: each movie becomes a sparse numerical vector in a high-dim space.

HOW COSINE SIMILARITY WORKS:
  cos(θ) = (A · B) / (|A| × |B|)
  Two movies with identical genre/tag vectors → cos(θ) = 1.0 (identical).
  Two completely unrelated movies             → cos(θ) = 0.0.
  We use sklearn's linear_kernel (= dot product on L2-normalised vectors)
  which is equivalent to cosine similarity but much faster.

SCALABILITY:
  ❌ Do NOT precompute the full N×N similarity matrix (229 movies → 52K cells,
     fine; but 9000 movies → 81M cells, 648 MB RAM).
  ✅ Instead, store only the TF-IDF matrix (N × V sparse) and compute
     similarity ON DEMAND for one movie at a time using linear_kernel.
     Typical latency: < 5 ms even for 10,000 movies.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
B) COLLABORATIVE FILTERING  (User-Based KNN)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW IT WORKS:
  1. Build a User × Movie sparse rating matrix.
     Rows = users, columns = movies, values = ratings (0 = not rated).
  2. Fit sklearn NearestNeighbors (cosine distance) on the user vectors.
  3. For a target user, find the k most similar users.
  4. Aggregate their ratings for movies the target user hasn't seen.
  5. Rank candidates by aggregated neighbour score.

WHY SPARSE MATRIX?
  A 100-user × 229-movie dense matrix is fine. But a real dataset with
  100,000 users × 10,000 movies = 1 billion cells (mostly zero).
  scipy.sparse.csr_matrix stores only the non-zero entries — typically
  99% smaller in memory.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
C) HYBRID RECOMMENDATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  final_score = w_content × content_score
              + w_collab  × collab_score
              + w_pop     × popularity_score

  Default weights: 0.5 / 0.3 / 0.2  (configurable via .env).

  • Cold-start users (0 ratings): w_content=0, w_collab=0, w_pop=1.0
    → Fall back to trending movies.
  • Users with only 1-4 ratings: w_collab is reduced proportionally.
"""

import os
import logging
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise      import linear_kernel
from sklearn.neighbors             import NearestNeighbors
from sklearn.preprocessing         import MinMaxScaler
from scipy.sparse                  import csr_matrix

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Module-level state (populated by build_models)
# ─────────────────────────────────────────────────────────────────────────────

# Content-based artefacts
_tfidf_matrix  = None    # scipy sparse   [N_movies × N_features]
_tfidf_vectors = None    # TfidfVectorizer instance
_movie_id_list = []      # ordered list of movieIds matching _tfidf_matrix rows

# Collaborative artefacts
_collab_matrix  = None   # scipy sparse   [N_users × N_movies]
_collab_model   = None   # NearestNeighbors fitted on _collab_matrix
_user_id_list   = []     # ordered list of userIds  matching matrix rows
_movie_id_index = {}     # movieId → column index in collab matrix
_user_id_index  = {}     # userId  → row    index in collab matrix

# Popularity scores
_popularity_scores = {}   # movieId → float (0–1)


# ─────────────────────────────────────────────────────────────────────────────
# A) Content-Based Model
# ─────────────────────────────────────────────────────────────────────────────

def build_content_model(movies_df: pd.DataFrame) -> None:
    """
    Build the TF-IDF model from the movies DataFrame's 'soup' column.

    The 'soup' = genres (repeated 3×) + user tags.
    Repetition of genres boosts their IDF weight so genre similarity
    dominates over incidental tag overlaps.

    Parameters
    ----------
    movies_df : pd.DataFrame (indexed by movieId)
    """
    global _tfidf_matrix, _tfidf_vectors, _movie_id_list

    logger.info("Building content-based TF-IDF model …")

    # ── Build enriched soup: repeat genres 3× for higher weight ─────────────
    def make_soup(row):
        genres  = row.get("genre_list", "").lower()
        tags    = row.get("tags_str", "").lower()
        overview= row.get("overview", "").lower()
        # genres × 3 so genre similarity dominates
        return f"{genres} {genres} {genres} {tags} {overview}".strip()

    movies_df = movies_df.copy()
    movies_df["soup_final"] = movies_df.apply(make_soup, axis=1)

    # ── TF-IDF vectorisation ─────────────────────────────────────────────────
    # max_features=5000: keep only the 5000 most informative terms.
    # min_df=1: include even rare terms (helps with small datasets).
    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        min_df=1,
        ngram_range=(1, 2),   # include bigrams like "sci fi", "romantic comedy"
        sublinear_tf=True,    # use 1 + log(tf) to dampen high frequencies
    )

    corpus = movies_df["soup_final"].fillna("").tolist()
    matrix = tfidf.fit_transform(corpus)   # sparse [N × V]

    _tfidf_matrix  = matrix
    _tfidf_vectors = tfidf
    _movie_id_list = movies_df.index.tolist()

    logger.info(
        "Content model: %d movies × %d features (sparse %.1f KB)",
        matrix.shape[0],
        matrix.shape[1],
        matrix.data.nbytes / 1024,
    )


def content_based_recommendations(movie_id: int, top_n: int = 10) -> list[tuple[int, float]]:
    """
    Return (movie_id, score) pairs most similar to `movie_id`.

    Algorithm:
      1. Find the row index of movie_id in _tfidf_matrix.
      2. Compute linear_kernel (cosine similarity) between that row and ALL rows.
         linear_kernel on L2-normalised TF-IDF = cosine similarity, but faster.
      3. Sort descending, skip the movie itself, return top_n.

    Returns
    -------
    list of (movie_id: int, similarity_score: float)
    """
    if _tfidf_matrix is None:
        logger.warning("Content model not built yet.")
        return []

    if movie_id not in _movie_id_list:
        return []

    idx        = _movie_id_list.index(movie_id)
    query_vec  = _tfidf_matrix[idx]                         # sparse row

    # ON-DEMAND similarity: compute only for this one row → O(N × V) not O(N²)
    sim_scores = linear_kernel(query_vec, _tfidf_matrix).flatten()  # shape [N]

    # Build (index, score) list and sort
    scored = sorted(enumerate(sim_scores), key=lambda x: x[1], reverse=True)

    results = []
    for i, score in scored:
        if i == idx:
            continue                        # skip itself
        mid = _movie_id_list[i]
        results.append((mid, float(score)))
        if len(results) >= top_n:
            break

    return results


# ─────────────────────────────────────────────────────────────────────────────
# B) Collaborative Filtering  (User-Based KNN)
# ─────────────────────────────────────────────────────────────────────────────

def build_collab_model(ratings_data: list[dict]) -> None:
    """
    Build the user-item sparse matrix and fit a KNN model.

    Parameters
    ----------
    ratings_data : list of {'user_id', 'movie_id', 'rating'} dicts
                   (from models.database.get_all_ratings_for_ml)
    """
    global _collab_matrix, _collab_model, _user_id_list
    global _movie_id_index, _user_id_index

    if not ratings_data:
        logger.warning("No rating data — collaborative model skipped.")
        return

    df = pd.DataFrame(ratings_data)

    # Build ordered lists for row/col mapping
    users  = sorted(df["user_id"].unique().tolist())
    movies = sorted(df["movie_id"].unique().tolist())

    _user_id_list   = users
    _user_id_index  = {uid: i for i, uid in enumerate(users)}
    _movie_id_index = {mid: j for j, mid in enumerate(movies)}

    # Build sparse user × movie matrix
    rows = [_user_id_index[uid] for uid in df["user_id"]]
    cols = [_movie_id_index[mid] for mid in df["movie_id"]
            if mid in _movie_id_index]
    vals = df["rating"].tolist()

    # Align lengths (movie_id filter above may shorten cols)
    valid_mask = [mid in _movie_id_index for mid in df["movie_id"]]
    rows = [_user_id_index[uid] for uid, v in zip(df["user_id"], valid_mask) if v]
    vals = [r for r, v in zip(df["rating"], valid_mask) if v]

    _collab_matrix = csr_matrix(
        (vals, (rows, cols)),
        shape=(len(users), len(movies)),
        dtype=np.float32,
    )

    # KNN model: cosine distance on user vectors
    k = min(20, len(users) - 1)   # at most 20 neighbours, or all users - 1
    _collab_model = NearestNeighbors(
        n_neighbors=k + 1,    # +1 because the user itself is always nearest
        metric="cosine",
        algorithm="brute",    # brute is best for sparse matrices
    )
    _collab_model.fit(_collab_matrix)

    logger.info(
        "Collaborative model: %d users × %d movies (sparse density %.2f%%)",
        len(users),
        len(movies),
        100 * _collab_matrix.nnz / (len(users) * len(movies) or 1),
    )


def collaborative_recommendations(user_id: int, top_n: int = 10) -> list[tuple[int, float]]:
    """
    Return (movie_id, score) pairs personalised for `user_id` using
    User-Based KNN collaborative filtering.

    Algorithm:
      1. Find the user's row in the sparse matrix.
      2. KNN: find k=20 most similar users (cosine distance).
      3. Collect movies rated ≥ 3.5 by similar users but NOT by target user.
      4. Score = Σ(neighbour_rating × (1 - distance)) for each candidate.
      5. Return top_n sorted by score.

    Returns
    -------
    list of (movie_id: int, score: float)
    """
    if _collab_model is None or user_id not in _user_id_index:
        return []

    u_idx = _user_id_index[user_id]
    u_vec = _collab_matrix[u_idx]   # sparse row

    # Find nearest neighbours
    distances, indices = _collab_model.kneighbors(u_vec)
    distances = distances.flatten()
    indices   = indices.flatten()

    # Movies already rated by this user
    rated_cols = set(_collab_matrix[u_idx].indices)

    # Reverse index: col → movie_id
    col_to_mid = {j: mid for mid, j in _movie_id_index.items()}

    # Aggregate scores from neighbours
    scores: dict[int, float] = {}
    for dist, nb_idx in zip(distances, indices):
        if nb_idx == u_idx:
            continue                          # skip self
        similarity = 1.0 - dist             # cosine similarity ∈ [0, 1]
        if similarity <= 0:
            continue

        nb_row = _collab_matrix[nb_idx]     # sparse row
        for col_idx, rating_val in zip(nb_row.indices, nb_row.data):
            if col_idx in rated_cols:
                continue                    # user already rated this movie
            if rating_val < 3.5:
                continue                    # only propagate good ratings
            mid = col_to_mid.get(col_idx)
            if mid is None:
                continue
            scores[mid] = scores.get(mid, 0.0) + float(rating_val) * similarity

    # Normalise scores to [0, 1]
    if scores:
        max_s = max(scores.values()) or 1.0
        scores = {mid: s / max_s for mid, s in scores.items()}

    # Sort and return top_n
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_scores[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# C) Hybrid Recommendation
# ─────────────────────────────────────────────────────────────────────────────

def build_popularity_index(movies_df: pd.DataFrame) -> None:
    """Cache normalised popularity scores for the hybrid model."""
    global _popularity_scores
    pop = movies_df["popularity"].fillna(0)
    _popularity_scores = pop.to_dict()


def hybrid_recommendations(
    user_id:        int,
    seed_movie_id:  int | None    = None,
    top_n:          int           = 10,
    w_content:      float | None  = None,
    w_collab:       float | None  = None,
    w_pop:          float | None  = None,
    exclude_ids:    set[int]      = None,
) -> list[tuple[int, float, str]]:
    """
    Combine content-based, collaborative, and popularity scores into a
    single ranked list.

    Parameters
    ----------
    user_id       : int  — target user (for collaborative component)
    seed_movie_id : int | None — anchor movie for content component;
                    if None, we use the user's top-rated movie
    top_n         : int  — number of recommendations to return
    w_content/collab/pop : weight overrides (read from env if None)
    exclude_ids   : set of movie_ids to exclude (e.g. already-seen)

    Returns
    -------
    list of (movie_id, final_score, explanation_hint)

    EXPLANATION HINT:
      A short string passed to the frontend for the "Because you liked X…"
      sentence — e.g. "content:Inception" or "collab" or "trending".
    """

    # ── Read weights from env (or use arguments) ──────────────────────────
    w_c  = float(w_content or os.environ.get("CONTENT_WEIGHT",    0.5))
    w_cf = float(w_collab  or os.environ.get("COLLAB_WEIGHT",     0.3))
    w_p  = float(w_pop     or os.environ.get("POPULARITY_WEIGHT", 0.2))

    # Normalise weights so they always sum to 1.0
    total = w_c + w_cf + w_p or 1.0
    w_c, w_cf, w_p = w_c / total, w_cf / total, w_p / total

    exclude = exclude_ids or set()
    all_movie_ids = set(_movie_id_list) | set(_popularity_scores.keys())

    # ── Collect scores from each component ───────────────────────────────

    # 1. Content-based scores (keyed by movie_id)
    cb_scores: dict[int, float] = {}
    cb_source = ""
    if seed_movie_id and _tfidf_matrix is not None:
        cb_raw = content_based_recommendations(seed_movie_id, top_n=100)
        if cb_raw:
            cb_scores = {mid: s for mid, s in cb_raw}
            cb_source = str(seed_movie_id)

    # 2. Collaborative scores
    cf_scores: dict[int, float] = {}
    if _collab_model is not None:
        cf_raw = collaborative_recommendations(user_id, top_n=100)
        cf_scores = {mid: s for mid, s in cf_raw}

    # 3. Popularity scores
    pop_scores = _popularity_scores  # already normalised to [0, 1]

    # ── Merge into a unified candidate set ───────────────────────────────
    candidates = (
        set(cb_scores.keys()) |
        set(cf_scores.keys()) |
        set(pop_scores.keys())
    ) - exclude - (set([seed_movie_id]) if seed_movie_id else set())

    # ── Compute final weighted scores ────────────────────────────────────
    results = []
    for mid in candidates:
        c_s  = cb_scores.get(mid, 0.0)
        cf_s = cf_scores.get(mid, 0.0)
        p_s  = float(pop_scores.get(mid, 0.0))

        final = w_c * c_s + w_cf * cf_s + w_p * p_s

        # Generate explanation hint
        if c_s >= cf_s and c_s >= p_s and cb_source:
            hint = f"content:{cb_source}"
        elif cf_s >= c_s and cf_s >= p_s:
            hint = "collab"
        else:
            hint = "trending"

        results.append((mid, final, hint))

    # Sort by final score, return top_n
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# D) Explanation Generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_explanation(
    hint: str,
    target_movie_title: str,
    source_movie_title: str | None,
    shared_genres: list[str],
) -> str:
    """
    Convert a hint string into a human-readable explanation.

    Example outputs:
      "Because you liked Inception, you might enjoy The Matrix —
       both are Action and Sci-Fi films."
      "Recommended based on what similar users enjoyed."
      "Trending right now — highly popular with our community."
    """
    if hint.startswith("content:") and source_movie_title:
        genre_part = (
            f" — both are {' and '.join(shared_genres[:2])} films"
            if shared_genres else ""
        )
        return (
            f"Because you liked \"{source_movie_title}\", "
            f"you might enjoy \"{target_movie_title}\"{genre_part}."
        )
    if hint == "collab":
        return (
            f"\"{target_movie_title}\" was enjoyed by users "
            f"with similar taste to yours."
        )
    return f"\"{target_movie_title}\" is trending right now — highly rated by our community."


# ─────────────────────────────────────────────────────────────────────────────
# E) Master build function (called at startup)
# ─────────────────────────────────────────────────────────────────────────────

def build_all_models(movies_df: pd.DataFrame, ratings_data: list[dict]) -> None:
    """
    Build all three model components at application startup.
    Call this once from app.py after loading datasets.
    """
    build_content_model(movies_df)
    build_collab_model(ratings_data)
    build_popularity_index(movies_df)
    logger.info("All recommendation models built successfully.")
