# StreamPulse - Multi-OTT AI Recommendation Engine 🚀

A full-stack, AI-powered Multi-OTT Streaming Recommendation web application built using **Python Flask**, **Scikit-learn TF-IDF Vectorizer**, and a modern **React + Tailwind CSS** glassmorphism frontend inspired by **JioHotstar** and **Amazon Prime Video**.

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
  - **Fallback**: Search redirect for other platforms.
- **"STREAM ON" Section**: Branded action buttons opening official links in a new tab (`target="_blank" rel="noopener noreferrer"`).

### 3. 🎨 High-Contrast JioHotstar + Amazon Prime Dark Theme
- **Glassmorphism Panels**: Deep dark background (`#090A0F`), smooth glass panels (`#13151D`), subtle borders (`border-white/10`), and glowing brand accents.
- **Centered Search Bar**: Large centered input bar (`max-w-3xl`) with keyboard shortcuts (`/` key focus), instant live query filtering across title, overview, cast, and director.
- **Sticky OTT Filter Bar**: Horizontal pill filters for `Netflix`, `Amazon Prime Video`, `JioHotstar`, `ZEE5`, `SonyLIV`, `Apple TV`, etc.
- **Media Type Switcher**: Tab switcher for `All Types`, `Movies`, and `TV / Web Series`.
- **Hero Banner**: Full-width cinematic header (`h-[60vh]`) with left dark gradient overlay, match score badge, overview, primary watch CTA button, and watchlist toggle.

### 4. 🎴 Movie Cards & Top 10 Strip
- **2:3 Poster Cards**: Vertical poster cards with primary OTT corner badges, rating badges, scale-on-hover effects.
- **Image Fallback Handler**: Robust `onError` event handler on `<img />` tags to render a sleek dark gradient fallback card with title text if poster links fail to load.
- **Top 10 Trending Section**: Numbered badges (#1 to #10 in Gold, Silver, Bronze) highlighting top Indian titles.

### 5. 🔖 Persistent Watchlist ("My Space")
- **LocalStorage Sync**: Persistent state saving saved watchlist items locally in browser.
- **Dedicated Screen**: Responsive grid of saved titles in "My Space".

---

## 🛠️ Architecture & Tech Stack

- **Backend**: Python 3.x, Flask, Flask-CORS, Pandas, Scikit-learn, NumPy.
- **Frontend**: React 18, Tailwind CSS, Lucide Icons, Google Fonts (Outfit & Inter), Babel Standalone.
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
├── app.py                          # Flask Server, REST API & TF-IDF Cosine Similarity Model
├── ott_utils.py                    # OTT Platform Semicolon Parsing & Direct URL Mapping
├── combined_movies_tv_india_ott_5k.csv # Dataset (1960 Indian Movies & Web Series)
├── templates/
│   └── index.html                  # React 18 + Tailwind Glassmorphism UI
├── requirements.txt                # Python Dependencies
├── .gitignore                      # Git Ignore Rules
└── README.md                       # Project Documentation
```

---

## 🏷️ License
Licensed under the MIT License. Developed for Indian Multi-OTT AI Recommendation Engine.
