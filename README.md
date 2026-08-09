# StreamPulse - Multi-OTT AI Recommendation Engine 🚀

A full-stack, AI-powered Multi-OTT Streaming Recommendation web application built using **Python Flask**, **Scikit-learn TF-IDF Vectorizer**, **SQLite Auth & Watchlist**, and a modern **React + Tailwind CSS** glassmorphic frontend inspired by **JioHotstar** and **Amazon Prime Video**.

---

## 🌟 Key Features & Highlights

### 1. 🤖 AI TF-IDF Recommendation Engine
- **Content-Based Filtering**: Built using `scikit-learn`'s `TfidfVectorizer` combining `Series_Title`, `Genre`, `Media_Type`, `Overview`, `Director`, and `Cast`.
- **Cosine Similarity Matrix**: Pre-computed $1960 \times 1960$ similarity matrix on startup to deliver instant top 6 recommendations (`/api/recommend/<id>`) with dynamic match scores (e.g. `98% Match`).

### 2. 🍿 Multi-OTT Direct Link Mapping & Platform Badges
- **Semicolon-Separated Parsing**: Parses complex `OTT_Platform` column values into clean lists of platforms.
- **Official Direct Streaming URLs**: Automatically maps platforms to official websites:
  - **Netflix** $\rightarrow$ `https://www.netflix.com`
  - **Amazon Prime Video** $\rightarrow$ `https://www.primevideo.com`
  - **JioHotstar** $\rightarrow$ `https://www.hotstar.com`
  - **ZEE5** $\rightarrow$ `https://www.zee5.com`
  - **SonyLIV** $\rightarrow$ `https://www.sonyliv.com`
  - **Apple TV** $\rightarrow$ `https://tv.apple.com`
  - **Lionsgate Play** $\rightarrow$ `https://lionsgateplay.com`
- **"WATCH ON OTT" Section**: Branded action buttons opening official links in a new tab (`target="_blank" rel="noopener noreferrer"`).

### 3. 📱 Crash-Proof Navigation & Mobile Detail Modal UX
- **State Routing & Tab Normalization**: Standardized view routing (`home`, `search`, `movies`, `tv`, `watchlist`) with seamless state handling and fallback content grid rendering.
- **Mobile Bottom Dock Collision Fix**: Automatically hides the floating bottom navigation bar when any detail modal or overlay is active (`isModalOpen === true`) and sets modal backdrop z-index to `z-[100]`.
- **Body Scroll Locking**: Prevents background body scrolling on modal open (`document.body.style.overflow = 'hidden'`) and restores scrolling upon modal close.
- **Mobile Touch Targets & Modal Padding**: Added generous bottom padding (`pb-32`) and `pointer-events-auto` to modal action buttons for effortless scrolling and instant tap responsiveness on mobile screens.

### 4. 🔒 SQLite Authentication & Persistent Watchlist ("My Space")
- **User Accounts & Auth**: Integrated SQLite database (`users.db`) with Werkzeug password hashing (`/api/auth/register`, `/api/auth/login`, `/api/auth/me`).
- **Cross-Device Watchlist Sync**: User-specific watchlist table in SQLite database synced with LocalStorage fallback for non-authenticated guests.
- **Styled Empty State**: Displays clear empty state card in My Space: `"Your Watchlist is empty. Explore movies to add them here!"`.

---

## 🛠️ Recent Technical Fixes & Enhancements

1. **State Routing & Blank Screen Prevention**:
   - Normalized active view states (`home`, `search`, `movies`, `tv`, `watchlist`).
   - Added content fallback grids so the main view never renders `null` or an empty div.
   - Wrapped React main workspace in a custom `ErrorBoundary` component to capture component failures gracefully.

2. **Safe React Icon Component**:
   - Replaced global Lucide CDN DOM-mutating `createIcons()` with an encapsulated React `<Icon>` component utilizing inline SVG vector paths.
   - Eliminates DOM reconciliation conflicts (`NotFoundError`) when switching tabs.

3. **Mobile Detail Modal & Z-Index Layering**:
   - Implemented `z-[100]` overlay z-index hierarchy covering sidebar and bottom dock.
   - Added `isModalOpen` prop to `<MobileBottomDock>` to unmount floating dock on modal open.
   - Enabled background scroll lock and added `pb-32` scroll padding inside the modal container.

---

## 🛠️ Architecture & Tech Stack

- **Backend**: Python 3.x, Flask, Flask-CORS, SQLite3, Pandas, Scikit-learn, NumPy, Werkzeug Security.
- **Frontend**: React 18, Tailwind CSS, Inline Vector Icons, Google Fonts (Outfit & Inter), Babel Standalone.
- **Database**: SQLite3 (`users.db` for users & user_watchlist).
- **Dataset**: `combined_movies_tv_india_ott_5k.csv` (1,960 clean titles across Indian streaming platforms).

---

## 📡 REST API Documentation

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `GET /` | `GET` | Serves unified StreamPulse React Frontend Web Application |
| `GET /api/movies` | `GET` | Returns filtered paginated movies/series. Params: `ott`, `media_type`, `genre`, `search`, `page`, `limit`, `sort` |
| `GET /api/movie/<id>` | `GET` | Returns full metadata for item, clean OTT list, streaming links, primary badge |
| `GET /api/recommend/<id>` | `GET` | Returns top 6 AI recommended titles based on TF-IDF Cosine Similarity |
| `GET /api/top10` | `GET` | Returns Top 10 trending items ranked by IMDb rating & vote count |
| `GET /api/genres` | `GET` | Returns list of unique genres and top titles per genre |
| `GET /api/stats` | `GET` | Returns catalog metrics (movies count, TV series count, platform count) |
| `POST /api/auth/register` | `POST` | Registers a new user account with hashed password |
| `POST /api/auth/login` | `POST` | Authenticates user credentials and returns session profile |
| `GET /api/auth/me` | `GET` | Fetches authenticated user profile by `user_id` |
| `GET /api/watchlist` | `GET` | Fetches saved watchlist items for a specific `user_id` |
| `POST /api/watchlist/toggle` | `POST` | Toggles (adds/removes) a movie in user's SQLite watchlist |

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.8+ installed on your system.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```

### 3. Open in Browser
Navigate to `http://127.0.0.1:5000` or `http://localhost:5000` to launch **StreamPulse**!

---

## 📁 Repository Structure

```
movies_Recommendation/
├── app.py                          # Flask Server, REST API, SQLite DB & TF-IDF Cosine Model
├── ott_utils.py                    # OTT Platform Semicolon Parsing & Direct URL Mapping
├── combined_movies_tv_india_ott_5k.csv # Dataset (1960 Indian Movies & Web Series)
├── users.db                        # SQLite Auth & Watchlist Database
├── templates/
│   └── index.html                  # React 18 + Tailwind Glassmorphism UI
├── requirements.txt                # Python Dependencies
├── .gitignore                      # Git Ignore Rules
└── README.md                       # Comprehensive Project Documentation
```

---

## 🏷️ License
Licensed under the MIT License. Developed for Indian Multi-OTT AI Recommendation Engine.
