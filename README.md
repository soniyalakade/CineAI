# CineAI — AI-Based Movie Recommendation System

A production-grade, full-stack movie recommendation web application powered by three
complementary Machine Learning algorithms, built on the MovieLens dataset.

---

## 📁 Project Structure

```
cineai/
│
├── app.py                       # Flask application factory + startup sequence
├── requirements.txt             # Python dependencies
├── .env                         # Environment variables (API keys, weights)
├── README.md
│
├── datasets/                    # MovieLens dataset files
│   ├── movies.csv               # movieId, title, genres
│   ├── ratings.csv              # userId, movieId, rating, timestamp
│   ├── links.csv                # movieId → imdbId, tmdbId
│   └── tags.csv                 # userId, movieId, free-text tag
│
├── models/
│   ├── database.py              # SQLite3 ORM layer (users, ratings, watchlist, history)
│   └── recommender.py           # ML engine: Content-Based + Collaborative + Hybrid
│
├── routes/
│   ├── auth.py                  # /auth/* — register, login, logout, session
│   ├── movies.py                # /api/movies/* — search, detail, rating, similar
│   └── recommendations.py       # /api/recommendations, /api/watchlist, /api/chat
│
├── utils/
│   ├── dataset_loader.py        # Loads & caches MovieLens CSVs into pandas DataFrames
│   ├── tmdb_api.py              # TMDB REST API integration (posters, overviews)
│   └── helpers.py               # Shared utilities: response builders, pagination
│
├── templates/
│   └── index.html               # Single-page application shell
│
├── static/
│   ├── css/main.css             # Cinematic dark theme (Netflix-inspired)
│   └── js/app.js                # SPA JavaScript — router, views, ML-powered UI
│
└── instance/
    └── cineai.db                # SQLite database (auto-created on first run)
```

---

## 🚀 Quick Start (5 minutes)

### Prerequisites
- Python 3.11+
- pip

### 1. Clone / unzip the project
```bash
cd cineai
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Add a TMDB API key for movie posters
Edit `.env` and set your key:
```
TMDB_API_KEY=your_actual_key_here
```
Get a free key at: https://www.themoviedb.org/settings/api

Without a key, the app uses stylish letter-avatar placeholders — all features still work.

### 5. Run the application
```bash
python app.py
```

Open **http://localhost:5000** in your browser.

### 6. Demo credentials
The app creates accounts via the Register form.
Suggested test accounts: `alice` / `password123`

---

## 🤖 How the AI/ML Works

### A) Content-Based Filtering

```
Movie Metadata
  genres × 3 + tags + overview
         ↓
    TF-IDF Vectorizer
  [229 movies × 484 features]
    (sparse matrix)
         ↓
  linear_kernel (ON DEMAND)     ← NOT a precomputed N×N matrix
  cosine similarity for 1 movie
         ↓
  Top-10 most similar movies
```

**TF-IDF** = Term Frequency × Inverse Document Frequency
- TF: how often a word appears in a movie's text
- IDF: penalises common words (e.g. "the") so rare/distinctive words matter more
- Genres are repeated 3× so "Sci-Fi" has more weight than a single overview word

**Cosine Similarity**: measures the angle between two movie vectors.
- Score = 1.0  → identical (same genres/tags)
- Score = 0.0  → completely unrelated
- We use `linear_kernel` (dot product on L2-normalised vectors) = cosine similarity
  but 3× faster and avoids recomputing norms.

**Scalability**: We store only the TF-IDF sparse matrix (N × V) and compute
similarity ON DEMAND per query — O(N × V) per request. A precomputed N×N
matrix for 10,000 movies would be 800 MB; our approach uses < 1 MB.

---

### B) Collaborative Filtering (User-Based KNN)

```
User Ratings (DB)
         ↓
  User × Movie sparse matrix
  (scipy.sparse.csr_matrix)
         ↓
  NearestNeighbors (cosine)
  → find k=20 similar users
         ↓
  Aggregate their high ratings
  (≥ 3.5★) for unseen movies
         ↓
  Normalise scores → [0,1]
         ↓
  Top-N recommendations
```

**Why sparse?** 100 users × 229 movies = only ~3,300 actual ratings out of
22,900 possible cells. Storing only non-zero values saves 85%+ memory.

**Cold-start**: If a user has 0 ratings, collaborative returns nothing and
the hybrid falls back to trending movies automatically.

---

### C) Hybrid Recommendation System

```python
final_score = 0.5 × content_score
            + 0.3 × collab_score
            + 0.2 × popularity_score
```

Weights are configurable in `.env` (must sum to 1.0):
```
CONTENT_WEIGHT=0.5
COLLAB_WEIGHT=0.3
POPULARITY_WEIGHT=0.2
```

The engine:
1. Runs content-based from the user's top-rated movie (seed)
2. Runs collaborative from their full rating history
3. Merges candidates into a unified score dict
4. Returns top-N sorted by final_score

**Explanation generation**:
Every recommendation includes a human-readable explanation:
> *"Because you liked Inception, you might enjoy Blade Runner 2049 — both are Sci-Fi and Action films."*

---

## 🗄️ Database Schema

```sql
users        (id, username, email, password_hash, created_at)
ratings      (id, user_id, movie_id, rating 0.5–5.0, review, created_at)
watchlist    (id, user_id, movie_id, added_at)
view_history (id, user_id, movie_id, viewed_at)
```

Passwords are hashed with Werkzeug's PBKDF2-SHA256. Plain-text passwords
are never stored.

---

## 🔌 REST API Reference

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/auth/register` | ✗ | Create account |
| POST | `/auth/login` | ✗ | Login |
| POST | `/auth/logout` | ✓ | Logout |
| GET | `/auth/me` | ✓ | Current user |
| GET | `/api/movies?q=<query>` | ✗ | Search / list movies |
| GET | `/api/movies/trending` | ✗ | Top movies by score |
| GET | `/api/movies/genre/<genre>` | ✗ | Movies by genre |
| GET | `/api/movies/<id>` | ✗ | Full movie detail |
| POST | `/api/movies/<id>/rate` | ✓ | Rate + review |
| GET | `/api/movies/<id>/similar` | ✗ | Content-based similar |
| GET | `/api/recommendations` | ✓ | Hybrid AI recommendations |
| GET | `/api/watchlist` | ✓ | Get watchlist |
| POST | `/api/watchlist/<id>` | ✓ | Add to watchlist |
| DELETE | `/api/watchlist/<id>` | ✓ | Remove from watchlist |
| GET | `/api/history` | ✓ | Recently viewed |
| POST | `/api/chat` | ✗ | AI chatbot |
| GET | `/health` | ✗ | Status + counts |

---

## 🎨 Frontend Architecture

The UI is a **Single-Page Application** rendered in `index.html` with all
logic in `static/js/app.js`. There is no JavaScript framework — pure ES6+.

Key design decisions:
- Visibility toggled via `.hidden` CSS class only — no inline `display` styles
- One `.view.active` at a time — router removes/adds `.active`
- All API calls centralised in `api()` / `GET()` / `POST()` / `DELETE()`
- `APP` object is the single source of truth for app state
- `esc()` function prevents XSS in all user-generated content

---

## 📊 Data Flow

```
Browser ──► Flask Route ──► utils/dataset_loader.py (pandas, in-memory)
                       └──► utils/tmdb_api.py (requests, per-movie cache)
                       └──► models/database.py (sqlite3, ratings/watchlist)
                       └──► models/recommender.py (sklearn, scipy)
                                   └──► JSON Response ──► app.js ──► DOM
```

---

## ⚙️ Startup Sequence

```
1. Load .env variables
2. Create Flask app
3. Initialise SQLite (CREATE TABLE IF NOT EXISTS)
4. Load MovieLens CSVs → pandas DataFrames (cached in memory)
5. Enrich top-50 movies via TMDB API (if key is set)
6. Build TF-IDF content model (sparse, ~19 KB)
7. Build collaborative KNN model (sparse user-item matrix)
8. Build popularity index
9. Register Blueprints → serve app
```

---

## 🚀 Deployment

### Local (development)
```bash
python app.py
```

### Production (Gunicorn + Nginx)
```bash
pip install gunicorn
gunicorn "app:create_app()" --bind 0.0.0.0:8000 --workers 4
```

Nginx config snippet:
```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
}
```

### Deploy to Railway / Render
1. Add a `Procfile`:
   ```
   web: gunicorn "app:create_app()" --bind 0.0.0.0:$PORT
   ```
2. Set environment variables in the platform dashboard
3. Push to GitHub and connect the repo

---

## 📚 Technologies

| Layer | Technology |
|-------|------------|
| Backend | Python 3.11, Flask 3.0 |
| Database | SQLite 3 (stdlib sqlite3) |
| ML | scikit-learn, scipy, pandas, numpy |
| Auth | Flask sessions, Werkzeug PBKDF2 |
| Posters | TMDB API / UI Avatars fallback |
| Frontend | Vanilla HTML5 / CSS3 / ES6+ |
| Fonts | Google Fonts (Bebas Neue, DM Sans) |
| Dataset | MovieLens (229 curated movies + 3,300 ratings) |

---

*Built as a production-quality AI/ML portfolio project.*
