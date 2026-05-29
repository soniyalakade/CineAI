"""
app.py
======
PURPOSE:
  Flask application entry point.
  Wires together all components and runs the startup sequence.

STARTUP SEQUENCE:
  1.  Load environment variables from .env
  2.  Create Flask app + configure secret key, session, DB path
  3.  Initialise SQLite database (create tables)
  4.  Load MovieLens datasets into memory (pandas DataFrames)
  5.  Enrich top-50 movies from TMDB (if API key is set)
  6.  Build ML models:
        a) TF-IDF content model
        b) Collaborative KNN model (uses ratings from DB)
        c) Popularity index
  7.  Register Flask Blueprints (routes)
  8.  Start development server

DATA FLOW SUMMARY:
  User Request
    └─► Flask Route
          ├─► dataset_loader  (pandas, in-memory)  ← MovieLens CSVs
          ├─► tmdb_api        (requests, cached)   ← TMDB REST API
          ├─► database.py     (sqlite3)             ← ratings/watchlist
          └─► recommender.py  (sklearn, scipy)      ← ML models
                └─► JSON Response to browser
"""

import os
import logging

# Load .env before anything else so os.environ is populated
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from flask import Flask, render_template, send_from_directory

# Configure logging early
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_app() -> Flask:
    """Application factory — builds and returns the Flask app."""

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    # ── Configuration ──────────────────────────────────────────────────────
    app.config["SECRET_KEY"]           = os.environ.get("SECRET_KEY", "dev-secret-change-me")
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["PERMANENT_SESSION_LIFETIME"] = 60 * 60 * 24 * 30   # 30 days

    # ── Database ───────────────────────────────────────────────────────────
    from models.database import init_app as db_init
    db_init(app)

    # ── Load MovieLens datasets ────────────────────────────────────────────
    from utils.dataset_loader import load_datasets
    datasets = load_datasets()
    movies_df = datasets["movies"]
    logger.info("MovieLens: %d movies loaded.", len(movies_df))

    # ── TMDB enrichment (top 50 movies at startup) ─────────────────────────
    from utils.tmdb_api import enrich_movies_df
    enrich_movies_df(movies_df, batch_size=50)

    # ── Build ML Models ────────────────────────────────────────────────────
    from models.recommender   import build_all_models
    from models.database       import get_all_ratings_for_ml
    db_ratings = get_all_ratings_for_ml()
    build_all_models(movies_df, db_ratings)

    # ── Register Blueprints ────────────────────────────────────────────────
    from routes.auth            import auth_bp
    from routes.movies          import movies_bp
    from routes.recommendations import rec_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(movies_bp)
    app.register_blueprint(rec_bp)

    # ── Frontend routes ────────────────────────────────────────────────────
    @app.route("/")
    def index():
        """Serve the single-page application shell."""
        return render_template("index.html")

    @app.route("/favicon.ico")
    def favicon():
        return send_from_directory(app.static_folder, "favicon.ico",
                                   mimetype="image/vnd.microsoft.icon")

    # ── Health check ───────────────────────────────────────────────────────
    @app.route("/health")
    def health():
        from flask import jsonify
        from utils.dataset_loader import get_movies_df
        return jsonify({
            "status":    "ok",
            "movies":    len(get_movies_df()),
            "db_ratings": len(get_all_ratings_for_ml()),
        })

    logger.info("CineAI application ready — http://localhost:%s",
                os.environ.get("FLASK_PORT", 5000))
    return app


# ── Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    application = create_app()
    application.run(
        debug   = os.environ.get("FLASK_DEBUG", "True").lower() == "true",
        host    = "0.0.0.0",
        port    = int(os.environ.get("FLASK_PORT", 5000)),
        use_reloader = False,   # Prevent double model loading in dev
    )
