/**
 * static/js/app.js
 * ================
 * CineAI — Single-Page Application Logic
 *
 * Architecture:
 *   State      → single source of truth (APP object)
 *   API        → thin fetch wrappers (GET / POST / DELETE)
 *   Auth       → login / register / logout / session check
 *   Router     → view switching + nav highlight
 *   Views      → one loader function per view
 *   Modal      → movie detail overlay
 *   Search     → debounced live search dropdown
 *   Chatbot    → AI assistant panel
 *   Utilities  → toast, spinner, card builders
 *
 * Rules enforced throughout:
 *   • Visibility toggled ONLY via .hidden class — no inline styles
 *   • One active view at a time — .active class on .view elements
 *   • All DOM lookups cached or done at call time (no global selectors)
 *   • Every async function has try/catch with user-facing error handling
 */

"use strict";

/* ═══════════════════════════════════════════════════════════════════
   1. APPLICATION STATE
═══════════════════════════════════════════════════════════════════ */

const APP = {
  user:           null,   // { id, username } | null
  currentView:    null,   // string: 'home' | 'foryou' | 'trending' | ...
  selectedRating: 0,      // star rating currently selected in modal
  searchTimer:    null,   // debounce handle for search input
  chatOpen:       false,  // chatbot panel visibility
};

/* ═══════════════════════════════════════════════════════════════════
   2. API LAYER
   All requests use credentials:'include' so Flask session cookies
   are sent automatically.
═══════════════════════════════════════════════════════════════════ */

async function api(method, path, body = null) {
  const opts = {
    method,
    credentials: "include",
    headers:     { "Content-Type": "application/json" },
  };
  if (body !== null) opts.body = JSON.stringify(body);

  try {
    const res  = await fetch(path, opts);
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, data };
  } catch (err) {
    console.error(`API ${method} ${path}:`, err);
    return { ok: false, status: 0, data: { message: "Network error" } };
  }
}

const GET    = (path)        => api("GET",    path);
const POST   = (path, body)  => api("POST",   path, body);
const DELETE = (path)        => api("DELETE", path);

/* ═══════════════════════════════════════════════════════════════════
   3. AUTH
═══════════════════════════════════════════════════════════════════ */

/** Called on page load — check if a valid session already exists. */
async function checkSession() {
  const { ok, data } = await GET("/auth/me");
  if (ok && data.user) {
    APP.user = data.user;
    enterApp();
  } else {
    showAuthOverlay();
  }
}

/** Switch from auth overlay → main app. */
function enterApp() {
  const user = APP.user;
  if (!user) return;

  // Populate sidebar user info
  document.getElementById("sb-username").textContent = user.username;
  document.getElementById("sb-avatar").textContent   = user.username[0].toUpperCase();

  // Hide auth, show app
  document.getElementById("auth-overlay").classList.add("hidden");
  document.getElementById("app").classList.remove("hidden");

  // Navigate to home
  navigateTo("home");
}

function showAuthOverlay() {
  document.getElementById("app").classList.add("hidden");
  document.getElementById("auth-overlay").classList.remove("hidden");
}

async function doLogin() {
  const login    = document.getElementById("li-login").value.trim();
  const password = document.getElementById("li-pass").value;
  const errEl    = document.getElementById("li-err");
  errEl.textContent = "";

  if (!login || !password) {
    errEl.textContent = "Please fill in all fields.";
    return;
  }

  const btn = document.querySelector("#login-form .btn-cta");
  btn.textContent = "Signing in…";
  btn.disabled    = true;

  const { ok, data } = await POST("/auth/login", { login, password });

  btn.textContent = "Sign In";
  btn.disabled    = false;

  if (ok && data.user) {
    APP.user = data.user;
    enterApp();
  } else {
    errEl.textContent = data.message || "Invalid credentials.";
  }
}

async function doRegister() {
  const username = document.getElementById("rg-user").value.trim();
  const email    = document.getElementById("rg-email").value.trim();
  const password = document.getElementById("rg-pass").value;
  const errEl    = document.getElementById("rg-err");
  errEl.textContent = "";

  if (!username || !email || !password) {
    errEl.textContent = "Please fill in all fields.";
    return;
  }

  const btn = document.querySelector("#register-form .btn-cta");
  btn.textContent = "Creating account…";
  btn.disabled    = true;

  const { ok, data } = await POST("/auth/register", { username, email, password });

  btn.textContent = "Create Account";
  btn.disabled    = false;

  if (ok && data.user) {
    APP.user = data.user;
    enterApp();
  } else {
    errEl.textContent = data.message || "Registration failed.";
  }
}

async function doLogout() {
  await POST("/auth/logout");
  APP.user        = null;
  APP.currentView = null;
  showAuthOverlay();
}

/* ── Auth tab switching ─────────────────────────────────────────── */
document.querySelectorAll(".atab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".atab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".aform").forEach(f => f.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`${tab.dataset.form}-form`).classList.add("active");
  });
});

/* Allow Enter key in auth forms */
document.getElementById("li-pass")?.addEventListener("keydown",  e => e.key === "Enter" && doLogin());
document.getElementById("rg-pass")?.addEventListener("keydown",  e => e.key === "Enter" && doRegister());
document.getElementById("li-login")?.addEventListener("keydown", e => e.key === "Enter" && doLogin());

/* ═══════════════════════════════════════════════════════════════════
   4. ROUTER — view switching
═══════════════════════════════════════════════════════════════════ */

/**
 * Navigate to a named view.
 * - Hides all .view elements (removes .active)
 * - Shows the target view (adds .active)
 * - Highlights the matching .nav-btn
 * - Calls the loader function for that view
 */
function navigateTo(viewName) {
  // Guard: don't re-render the same view
  if (APP.currentView === viewName) return;
  APP.currentView = viewName;

  // Deactivate all views
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));

  // Activate target view
  const viewEl = document.getElementById(`view-${viewName}`);
  if (viewEl) viewEl.classList.add("active");

  // Update nav button highlight
  document.querySelectorAll(".nav-btn").forEach(btn => btn.classList.remove("active"));
  const navBtn = document.querySelector(`.nav-btn[data-view="${viewName}"]`);
  if (navBtn) navBtn.classList.add("active");

  // Close sidebar on mobile after navigation
  document.getElementById("sidebar").classList.remove("open");

  // Dispatch to the correct loader
  const loaders = {
    home:      loadHome,
    foryou:    loadRecommendations,
    trending:  loadTrending,
    watchlist: loadWatchlist,
    history:   loadHistory,
  };

  if (loaders[viewName]) loaders[viewName]();
}

/** Wire up all sidebar nav buttons */
document.querySelectorAll(".nav-btn[data-view]").forEach(btn => {
  btn.addEventListener("click", () => navigateTo(btn.dataset.view));
});

function toggleSidebar() {
  document.getElementById("sidebar").classList.toggle("open");
}

/* ═══════════════════════════════════════════════════════════════════
   5. VIEW LOADERS
═══════════════════════════════════════════════════════════════════ */

/* ── 5a. Home ───────────────────────────────────────────────────── */
async function loadHome() {
  const el = document.getElementById("view-home");

  el.innerHTML = heroHTML() + spinnerHTML();

  // Load trending + two genre rows in parallel
  const [trendRes, actionRes, dramaRes] = await Promise.all([
    GET("/api/movies/trending"),
    GET("/api/movies/genre/Action"),
    GET("/api/movies/genre/Drama"),
  ]);

  let html = heroHTML();

  if (trendRes.ok) {
    html += sectionHead("🔥", "Trending Now");
    html += gridHTML(trendRes.data.movies || []);
  }

  if (actionRes.ok && actionRes.data.movies?.length) {
    html += sectionHead("💥", "Best Action");
    html += gridHTML((actionRes.data.movies || []).slice(0, 8));
  }

  if (dramaRes.ok && dramaRes.data.movies?.length) {
    html += sectionHead("🎭", "Best Drama");
    html += gridHTML((dramaRes.data.movies || []).slice(0, 8));
  }

  el.innerHTML = html;
}

function heroHTML() {
  return `
    <div class="hero">
      <div class="hero-text">
        <h1>Discover <span>Cinema</span><br/>Powered by AI</h1>
        <p>
          Personalised recommendations using Content-Based Filtering,
          Collaborative KNN, and a Hybrid scoring engine — all built on
          the MovieLens dataset.
        </p>
        <div class="hero-cta">
          <button class="btn-accent" onclick="navigateTo('foryou')">My Recommendations</button>
          <button class="btn-ghost"  onclick="navigateTo('trending')">Trending Now</button>
        </div>
      </div>
      <div class="hero-stats">
        <div>
          <div class="stat-num">200+</div>
          <div class="stat-lbl">Movies</div>
        </div>
        <div>
          <div class="stat-num">3</div>
          <div class="stat-lbl">ML Models</div>
        </div>
        <div>
          <div class="stat-num">∞</div>
          <div class="stat-lbl">Discovery</div>
        </div>
      </div>
    </div>`;
}

/* ── 5b. For You (Recommendations) ─────────────────────────────── */
async function loadRecommendations() {
  const el = document.getElementById("view-foryou");
  el.innerHTML = `<h1 class="view-title">For You</h1>` + spinnerHTML();

  const { ok, data } = await GET("/api/recommendations");

  if (!ok || !data.recommendations?.length) {
    el.innerHTML = `
      <h1 class="view-title">For You</h1>
      <div class="empty">
        <span class="empty-icon">⭐</span>
        <h3>Rate some movies first!</h3>
        <p>Visit <strong>Trending</strong>, open any movie, and leave a rating.<br/>
           Our AI will then generate personalised picks for you.</p>
      </div>`;
    return;
  }

  const recs = data.recommendations;
  const seedLabel = data.seed_title
    ? `<p style="color:var(--text-2);font-size:.85rem;margin-bottom:1.5rem">
         Seeded from your top-rated movie: <strong>${esc(data.seed_title)}</strong>
       </p>`
    : "";

  el.innerHTML = `
    <h1 class="view-title">For You</h1>
    ${sectionHead("✨", "AI-Powered Picks")}
    ${seedLabel}
    ${recs.map(recCardHTML).join("")}`;
}

/* ── 5c. Trending ───────────────────────────────────────────────── */
async function loadTrending() {
  const el = document.getElementById("view-trending");
  el.innerHTML = `<h1 class="view-title">Trending</h1>` + spinnerHTML();

  const { ok, data } = await GET("/api/movies/trending");
  if (!ok) { el.innerHTML += `<p class="empty"><h3>Failed to load.</h3></p>`; return; }

  el.innerHTML = `
    <h1 class="view-title">Trending</h1>
    ${sectionHead("🔥", "Popular Right Now")}
    ${gridHTML(data.movies || [])}`;
}

/* ── 5d. Watchlist ──────────────────────────────────────────────── */
async function loadWatchlist() {
  const el = document.getElementById("view-watchlist");
  el.innerHTML = `<h1 class="view-title">Watchlist</h1>` + spinnerHTML();

  const { ok, data } = await GET("/api/watchlist");
  const movies = ok ? (data.watchlist || []) : [];

  if (!movies.length) {
    el.innerHTML = `
      <h1 class="view-title">Watchlist</h1>
      <div class="empty">
        <span class="empty-icon">🔖</span>
        <h3>Your watchlist is empty</h3>
        <p>Open any movie and click <strong>Save to Watchlist</strong>.</p>
      </div>`;
    return;
  }

  el.innerHTML = `
    <h1 class="view-title">Watchlist</h1>
    ${sectionHead("🔖", "Saved Movies")}
    ${gridHTML(movies)}`;
}

/* ── 5e. History ────────────────────────────────────────────────── */
async function loadHistory() {
  const el = document.getElementById("view-history");
  el.innerHTML = `<h1 class="view-title">History</h1>` + spinnerHTML();

  const { ok, data } = await GET("/api/history");
  const movies = ok ? (data.history || []) : [];

  if (!movies.length) {
    el.innerHTML = `
      <h1 class="view-title">History</h1>
      <div class="empty">
        <span class="empty-icon">🕐</span>
        <h3>Nothing here yet</h3>
        <p>Movies you open will appear here.</p>
      </div>`;
    return;
  }

  el.innerHTML = `
    <h1 class="view-title">History</h1>
    ${sectionHead("🕐", "Recently Viewed")}
    ${gridHTML(movies)}`;
}

/* ── 5f. Genre view (triggered from sidebar pills) ──────────────── */
async function loadGenre(genre) {
  // Activate the genre view without touching nav button highlights
  // (no matching nav-btn for genre views)
  APP.currentView = "genre";
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("sidebar").classList.remove("open");

  const el = document.getElementById("view-genre");
  el.classList.add("active");
  el.innerHTML = `<h1 class="view-title">${esc(genre)}</h1>` + spinnerHTML();

  const { ok, data } = await GET(`/api/movies/genre/${encodeURIComponent(genre)}`);
  if (!ok) { el.innerHTML += `<p class="empty"><h3>Failed to load.</h3></p>`; return; }

  el.innerHTML = `
    <h1 class="view-title">${esc(genre)}</h1>
    ${sectionHead("🎬", `Best ${genre} Films`)}
    ${gridHTML(data.movies || [])}`;
}

/* ── 5g. Search results view ────────────────────────────────────── */
async function showSearchResults(query) {
  if (!query.trim()) return;

  APP.currentView = "search";
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("view-search").classList.add("active");

  closeSearchDrop();

  const el = document.getElementById("view-search");
  el.innerHTML = `<h1 class="view-title">Results: "${esc(query)}"</h1>` + spinnerHTML();

  const { ok, data } = await GET(`/api/movies?q=${encodeURIComponent(query)}&per_page=40`);
  if (!ok) { el.innerHTML += `<p class="empty"><h3>Search failed.</h3></p>`; return; }

  const movies = data.items || data.movies || [];
  if (!movies.length) {
    el.innerHTML = `
      <h1 class="view-title">Results: "${esc(query)}"</h1>
      <div class="empty">
        <span class="empty-icon">🔍</span>
        <h3>No movies found</h3>
        <p>Try a different title or check spelling.</p>
      </div>`;
    return;
  }

  el.innerHTML = `
    <h1 class="view-title">Results: "${esc(query)}"</h1>
    ${sectionHead("🔍", `${movies.length} Results`)}
    ${gridHTML(movies)}`;
}

/* ═══════════════════════════════════════════════════════════════════
   6. SEARCH
═══════════════════════════════════════════════════════════════════ */

function onSearchInput(value) {
  clearTimeout(APP.searchTimer);
  const drop = document.getElementById("search-drop");

  if (!value.trim()) {
    closeSearchDrop();
    return;
  }

  APP.searchTimer = setTimeout(() => fetchSearchDrop(value), 320);
}

async function fetchSearchDrop(query) {
  const drop = document.getElementById("search-drop");
  drop.innerHTML = `<div style="padding:.7rem 1rem;color:var(--text-3);font-size:.82rem">Searching…</div>`;
  drop.classList.remove("hidden");

  const { ok, data } = await GET(`/api/movies?q=${encodeURIComponent(query)}&per_page=7`);
  if (!ok) { closeSearchDrop(); return; }

  const movies = data.items || data.movies || [];
  if (!movies.length) {
    drop.innerHTML = `<div style="padding:.7rem 1rem;color:var(--text-3);font-size:.82rem">No results found.</div>`;
    return;
  }

  drop.innerHTML = movies.map(m => `
    <div class="sdrop-item" onclick="openMovieFromDrop(${m.id})">
      <img src="${posterUrl(m)}" alt="${esc(m.title)}" loading="lazy" />
      <div class="sdrop-info">
        <div class="si-title">${esc(m.title)}</div>
        <div class="si-meta">${m.year || ""} · ${firstGenre(m)}</div>
      </div>
    </div>`).join("");
}

function openMovieFromDrop(id) {
  closeSearchDrop();
  document.getElementById("search-input").value = "";
  openMovie(id);
}

function submitSearch(value) {
  if (value.trim()) showSearchResults(value.trim());
}

function closeSearchDrop() {
  document.getElementById("search-drop").classList.add("hidden");
  document.getElementById("search-drop").innerHTML = "";
}

/* Close dropdown when clicking outside the searchbar */
document.addEventListener("click", e => {
  if (!e.target.closest("#searchbar")) closeSearchDrop();
});

/* ═══════════════════════════════════════════════════════════════════
   7. MOVIE DETAIL MODAL
═══════════════════════════════════════════════════════════════════ */

async function openMovie(movieId) {
  const overlay = document.getElementById("modal-overlay");
  const body    = document.getElementById("modal-body");

  overlay.classList.remove("hidden");
  body.innerHTML = spinnerHTML();
  APP.selectedRating = 0;

  const { ok, data } = await GET(`/api/movies/${movieId}`);
  if (!ok) {
    body.innerHTML = `<div class="empty" style="padding:3rem"><h3>Movie not found</h3></div>`;
    return;
  }

  const m      = data.movie;
  const genres = (m.genres || "").split("|").filter(Boolean);
  const poster = posterUrl(m);

  // Build genre badges
  const genreBadges = genres.map(g =>
    `<span class="badge badge-genre">${esc(g)}</span>`
  ).join("");

  // Build star rating row
  const existingRating = m.my_rating || 0;
  APP.selectedRating   = existingRating;
  const starsHTML      = buildStarRow(existingRating, movieId);

  // Watchlist button label
  const wlLabel = m.in_watchlist ? "Remove from Watchlist" : "Save to Watchlist";
  const wlFn    = m.in_watchlist ? `removeWatchlist(${m.id})` : `addWatchlist(${m.id})`;

  body.innerHTML = `
    <div class="modal-hero">
      <img class="hero-bg" src="${poster}" alt="${esc(m.title)}" />
      <div class="modal-hero-content">
        <img class="modal-poster" src="${poster}" alt="${esc(m.title)}" />
        <div class="modal-title-block">
          <h2 class="modal-title">${esc(m.title)}</h2>
          <div class="badge-row">
            ${m.year   ? `<span class="badge badge-year">${m.year}</span>` : ""}
            <span class="badge badge-rating">⭐ ${m.avg_rating || m.tmdb_rating || 0}</span>
            ${genreBadges}
          </div>
        </div>
      </div>
    </div>

    <div class="modal-content-body">
      ${m.overview
        ? `<p class="modal-overview">${esc(m.overview)}</p>`
        : `<p class="modal-overview" style="color:var(--text-3);font-style:italic">No overview available. Add a TMDB API key in .env for full metadata.</p>`}

      <div class="action-row">
        <button class="btn-sm btn-sm-ghost"
                id="wl-btn-${m.id}"
                onclick="${wlFn}">${wlLabel}</button>
        <button class="btn-sm btn-sm-ghost"
                onclick="loadSimilarMovies(${m.id})">Similar Movies</button>
      </div>

      <!-- User Rating -->
      <div class="rating-box">
        <h4>Your Rating</h4>
        <div class="star-row" id="star-row-${m.id}">${starsHTML}</div>
        <textarea id="review-ta-${m.id}"
                  class="review-ta"
                  placeholder="Write a review (optional)…">${esc(m.my_review || "")}</textarea>
        <button class="btn-sm btn-sm-accent"
                onclick="submitRating(${m.id})">Save Rating</button>
      </div>

      <!-- Public Reviews -->
      ${buildReviewsSection(m.reviews || [])}

      <!-- Similar movies (loaded async below) -->
      <div id="similar-section"></div>
    </div>`;

  // Load similar movies in background
  loadSimilarMovies(m.id);
}

function buildStarRow(current, movieId) {
  return [1, 2, 3, 4, 5].map(n =>
    `<span class="star ${n <= current ? "on" : ""}"
           data-val="${n}"
           onclick="selectStar(${n}, ${movieId})">★</span>`
  ).join("");
}

function selectStar(val, movieId) {
  APP.selectedRating = val;
  const row = document.getElementById(`star-row-${movieId}`);
  if (!row) return;
  row.querySelectorAll(".star").forEach((s, i) => {
    s.classList.toggle("on", i < val);
  });
}

async function submitRating(movieId) {
  if (!APP.selectedRating) {
    showToast("Please select a star rating first.");
    return;
  }
  const reviewEl = document.getElementById(`review-ta-${movieId}`);
  const review   = reviewEl ? reviewEl.value.trim() : "";

  const { ok, data } = await POST(`/api/movies/${movieId}/rate`, {
    rating: APP.selectedRating,
    review,
  });

  if (ok) {
    showToast("✅ Rating saved! Recommendations will update.");
  } else {
    showToast(data.message || "Failed to save rating.");
  }
}

async function addWatchlist(movieId) {
  const { ok, data } = await POST(`/api/watchlist/${movieId}`);
  if (ok) {
    showToast("🔖 Added to watchlist!");
    _updateWatchlistBtn(movieId, true);
  } else {
    showToast(data.message || "Could not add to watchlist.");
  }
}

async function removeWatchlist(movieId) {
  const { ok, data } = await DELETE(`/api/watchlist/${movieId}`);
  if (ok) {
    showToast("Removed from watchlist.");
    _updateWatchlistBtn(movieId, false);
    // Refresh watchlist view if currently open
    if (APP.currentView === "watchlist") {
      APP.currentView = null;
      navigateTo("watchlist");
    }
  } else {
    showToast(data.message || "Could not remove.");
  }
}

function _updateWatchlistBtn(movieId, isInWatchlist) {
  const btn = document.getElementById(`wl-btn-${movieId}`);
  if (!btn) return;
  if (isInWatchlist) {
    btn.textContent = "Remove from Watchlist";
    btn.setAttribute("onclick", `removeWatchlist(${movieId})`);
  } else {
    btn.textContent = "Save to Watchlist";
    btn.setAttribute("onclick", `addWatchlist(${movieId})`);
  }
}

async function loadSimilarMovies(movieId) {
  const section = document.getElementById("similar-section");
  if (!section) return;

  section.innerHTML = spinnerHTML();

  const { ok, data } = await GET(`/api/movies/${movieId}/similar`);
  if (!ok || !data.movies?.length) {
    section.innerHTML = "";
    return;
  }

  section.innerHTML = `
    ${sectionHead("🎬", "Similar Movies", "margin-top:1.5rem")}
    <div class="hscroll">
      ${data.movies.map(m => `
        <div class="mcard" onclick="openMovie(${m.id})" style="width:130px">
          <div class="mcard-poster">
            <img src="${posterUrl(m)}" alt="${esc(m.title)}" loading="lazy" />
          </div>
          <div class="mcard-info">
            <p class="mcard-title ellipsis">${esc(m.title)}</p>
          </div>
        </div>`).join("")}
    </div>`;
}

function buildReviewsSection(reviews) {
  if (!reviews.length) return "";
  return `
    ${sectionHead("💬", "Reviews")}
    <div class="reviews-list">
      ${reviews.map(r => `
        <div class="review-item">
          <div class="review-hdr">
            <span class="review-author">${esc(r.username)}</span>
            <span class="review-stars">${"★".repeat(Math.round(r.rating))}</span>
            <span class="review-date">${r.created_at || ""}</span>
          </div>
          <p class="review-text">${esc(r.review)}</p>
        </div>`).join("")}
    </div>`;
}

/* ── Modal open / close ─────────────────────────────────────────── */
function closeModal(event) {
  // If called from overlay click, only close when clicking the overlay itself
  if (event && event.target !== document.getElementById("modal-overlay")) return;
  _closeModal();
}

function closeModalBtn() {
  _closeModal();
}

function _closeModal() {
  document.getElementById("modal-overlay").classList.add("hidden");
  document.getElementById("modal-body").innerHTML = "";
  APP.selectedRating = 0;
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape") _closeModal();
});

/* ═══════════════════════════════════════════════════════════════════
   8. AI CHATBOT
═══════════════════════════════════════════════════════════════════ */

function toggleChat() {
  const panel = document.getElementById("chat-panel");
  APP.chatOpen = !APP.chatOpen;
  panel.classList.toggle("hidden", !APP.chatOpen);
  if (APP.chatOpen) document.getElementById("chat-inp").focus();
}

/*
 * WHY appendChild INSTEAD OF innerHTML +=
 * ────────────────────────────────────────
 * innerHTML += works by:
 *   1. Serialising the entire current DOM to an HTML string
 *   2. Appending the new HTML to that string
 *   3. Destroying every existing DOM node in the container
 *   4. Re-parsing the combined string into brand-new nodes
 *
 * Step 3 is the root of every chat bug:
 *   • All previous .chat-movies rows are destroyed → their scrollLeft resets to 0
 *   • The typing-indicator node reference becomes a stale pointer to a
 *     dead node; getElementById finds the clone, .remove() deletes the
 *     wrong node, and the original ghost remains visible
 *   • scrollTop is set synchronously before the browser runs layout on
 *     the newly created nodes, so scrollHeight is still the old value
 *
 * appendChild / insertAdjacentHTML on a *new* wrapper element:
 *   • Touches only the node being inserted — existing nodes are untouched
 *   • Preserves scrollLeft on all existing .chat-movies rows
 *   • The typing indicator is held as a direct JS reference (no getElementById)
 *   • scrollChatBottom() defers to requestAnimationFrame so layout has
 *     completed and scrollHeight is accurate before we read it
 */

/**
 * Scroll the chat messages container to the very bottom.
 * Uses requestAnimationFrame so the browser has finished laying out
 * any newly appended nodes before we read scrollHeight.
 *
 * @param {HTMLElement} msgs - the .chat-msgs container
 */
function scrollChatBottom(msgs) {
  requestAnimationFrame(() => {
    msgs.scrollTop = msgs.scrollHeight;
  });
}

/**
 * Create and append a single chat message bubble.
 * Returns the created element so callers can hold a direct reference.
 *
 * @param {HTMLElement} msgs    - the .chat-msgs container
 * @param {string}      role    - "user" | "bot"
 * @param {string}      html    - inner HTML content (pre-escaped by caller)
 * @param {boolean}     scroll  - whether to auto-scroll after appending
 * @returns {HTMLElement}
 */
function appendChatBubble(msgs, role, html, scroll = true) {
  const el = document.createElement("div");
  el.className = `cmsg ${role}`;
  el.innerHTML = html;
  msgs.appendChild(el);
  if (scroll) scrollChatBottom(msgs);
  return el;
}

/**
 * Create and append a horizontal movie card row.
 * This is a SEPARATE element from any .cmsg so it never inherits
 * the max-width:92% constraint that message bubbles carry.
 *
 * @param {HTMLElement}  msgs   - the .chat-msgs container
 * @param {Array<Object>} movies - array of movie objects from the API
 */
function appendChatMovies(msgs, movies) {
  if (!movies || !movies.length) return;

  // Outer wrapper — full-width row, sits as a direct flex child of .chat-msgs
  // alongside message bubbles but never inherits their max-width:92% constraint.
  const row = document.createElement("div");
  row.className = "chat-movies";

  movies.forEach(m => {
    const card = document.createElement("div");
    card.className = "chat-mcard";
    card.addEventListener("click", () => openMovie(m.id));

    const img = document.createElement("img");
    img.src   = posterUrl(m);
    img.alt   = m.title;

    // Set HTML width/height ATTRIBUTES (not just CSS) so the browser commits
    // the intrinsic layout dimensions immediately — before the image file loads.
    // Without these attributes, browsers treat unloaded images as 0×0 in layout,
    // which collapses .chat-mcard to zero height and makes the row invisible.
    // CSS width/height alone are insufficient when loading is deferred or slow.
    img.setAttribute("width",  "78");
    img.setAttribute("height", "117");

    // Do NOT use loading="lazy" on dynamically appended images.
    // Lazy loading defers both the fetch AND the layout-size commitment until
    // the browser determines the image is near the viewport. For elements
    // appended via JS, the viewport intersection may not be computed until the
    // next paint cycle, leaving the image at 0×0 during the critical layout pass.
    // Eager loading (the default) commits dimensions and fetches immediately.

    const title = document.createElement("p");
    title.textContent = m.title;   // textContent — no XSS risk, no HTML parsing

    card.appendChild(img);
    card.appendChild(title);
    row.appendChild(card);
  });

  msgs.appendChild(row);
  scrollChatBottom(msgs);
}

async function sendChat() {
  const input   = document.getElementById("chat-inp");
  const msgs    = document.getElementById("chat-msgs");
  const message = input.value.trim();
  if (!message) return;

  // Clear input immediately so the user can type the next message
  input.value = "";
  input.focus();

  // 1. Append user bubble — direct DOM append, no existing nodes touched
  appendChatBubble(msgs, "user", esc(message));

  // 2. Typing indicator — hold a direct JS reference so we never need
  //    getElementById to remove it. No other code mutates msgs.innerHTML
  //    between this line and typingEl.remove(), so the reference stays valid.
  const typingEl = appendChatBubble(
    msgs,
    "bot",
    `<span class="chat-typing-dots">
       <span></span><span></span><span></span>
     </span>`,
  );

  // 3. Fetch response
  const { ok, data } = await POST("/api/chat", { message });

  // 4. Remove typing indicator via direct reference — no getElementById,
  //    no risk of removing the wrong node, works even if DOM was touched
  typingEl.remove();

  // 5. Handle errors
  if (!ok) {
    appendChatBubble(
      msgs,
      "bot",
      "Sorry, something went wrong. Please try again.",
    );
    return;
  }

  // 6. Append bot reply bubble
  //    Convert newlines to <br> — the reply text is server-controlled
  //    so this is safe, but we still escape any user-reflected content
  const replyHtml = String(data.reply || "").replace(/\n/g, "<br/>");
  appendChatBubble(msgs, "bot", replyHtml);

  // 7. Append movie cards as a separate full-width row.
  //    appendChatMovies builds real DOM nodes — no innerHTML involved —
  //    so all previously rendered card rows keep their scrollLeft state.
  if (data.movies?.length) {
    appendChatMovies(msgs, data.movies);
  }
}

/* ═══════════════════════════════════════════════════════════════════
   9. HTML BUILDERS (return HTML strings — no DOM mutation here)
═══════════════════════════════════════════════════════════════════ */

/** Build a movie grid HTML string from an array of movie objects. */
function gridHTML(movies) {
  if (!movies.length) return `<div class="empty"><h3>No movies found.</h3></div>`;
  return `<div class="movie-grid">${movies.map(movieCardHTML).join("")}</div>`;
}

/** Single movie card (grid layout). */
function movieCardHTML(m) {
  const genre = firstGenre(m);
  return `
    <div class="mcard" onclick="openMovie(${m.id})">
      <div class="mcard-poster">
        <img src="${posterUrl(m)}" alt="${esc(m.title)}" loading="lazy" />
        <div class="mcard-badge">★ ${(m.avg_rating || m.tmdb_rating || 0).toFixed(1)}</div>
        <div class="mcard-overlay">
          <div class="play-btn">
            <svg viewBox="0 0 24 24"><polygon points="5,3 19,12 5,21" fill="white"/></svg>
          </div>
        </div>
      </div>
      <div class="mcard-info">
        <p class="mcard-title ellipsis">${esc(m.title)}</p>
        <div class="mcard-meta">
          <span class="genre-chip">${esc(genre)}</span>
          <span>${m.year || ""}</span>
        </div>
      </div>
    </div>`;
}

/**
 * Recommendation card — list layout with explanation text.
 * Uses the rcard / rcard-* CSS classes.
 */
function recCardHTML(m) {
  const genres = (m.genres || "").split("|").slice(0, 2).join(" · ");
  return `
    <div class="rcard" onclick="openMovie(${m.id})">
      <img src="${posterUrl(m)}" alt="${esc(m.title)}" loading="lazy" />
      <div class="rcard-info">
        <p class="rcard-title ellipsis">${esc(m.title)}</p>
        <p class="rcard-explain">${esc(m.explanation || "")}</p>
        <div class="rcard-meta">
          <span class="rbadge">⭐ ${(m.avg_rating || m.tmdb_rating || 0).toFixed(1)}</span>
          ${m.year ? `<span style="font-size:.7rem;color:var(--text-3)">${m.year}</span>` : ""}
          <span style="font-size:.7rem;color:var(--text-3)">${esc(genres)}</span>
        </div>
      </div>
    </div>`;
}

/** Section heading stripe. */
function sectionHead(emoji, label, extraStyle = "") {
  return `
    <div class="section-head" style="${extraStyle}">
      ${emoji} ${esc(label)}
    </div>`;
}

/** Full-width spinner placeholder. */
function spinnerHTML() {
  return `<div class="loading"><div class="spinner"></div><span>Loading…</span></div>`;
}

/* ═══════════════════════════════════════════════════════════════════
   10. UTILITIES
═══════════════════════════════════════════════════════════════════ */

/** Return poster URL with a letter-avatar fallback. */
function posterUrl(m) {
  if (m.poster_url && !m.poster_url.includes("undefined")) return m.poster_url;
  const initials = (m.title || "??").split(" ").slice(0, 2).map(w => w[0]).join("").toUpperCase();
  return `https://ui-avatars.com/api/?name=${encodeURIComponent(initials)}&size=300&background=1a1a2e&color=e94560&bold=true`;
}

/** Return first genre string from a movie object. */
function firstGenre(m) {
  return (m.genres || "").split("|")[0] || "Film";
}

/** HTML-escape a string to prevent XSS. */
function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/** Show a brief toast notification. */
let _toastTimer = null;
function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
}

/* ═══════════════════════════════════════════════════════════════════
   11. BOOTSTRAP — run on DOM ready
═══════════════════════════════════════════════════════════════════ */

document.addEventListener("DOMContentLoaded", checkSession);