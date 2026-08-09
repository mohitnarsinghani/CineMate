import os
import json
import sqlite3
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from werkzeug.security import generate_password_hash, check_password_hash

from ott_utils import parse_ott_platforms, get_ott_direct_link, get_platform_badge_info

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# Global variables for dataset and recommendation model
DATASET_PATH = os.path.join(os.path.dirname(__file__), 'combined_movies_tv_india_ott_5k.csv')
DB_PATH = '/tmp/users.db' if os.environ.get('VERCEL') else os.path.join(os.path.dirname(__file__), 'users.db')

df_movies = None
cosine_sim_matrix = None
overview_sim_matrix = None
all_unique_genres = []
all_unique_otts = []

def init_db():
    """Initializes SQLite Database for User Accounts & Watchlists."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create User Watchlist table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            movie_id INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id),
            UNIQUE(user_id, movie_id)
        )
    ''')
    
    conn.commit()
    conn.close()
    print("SQLite Auth & Watchlist Database Initialized Successfully!")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def parse_genres_set(g_str):
    return set(x.strip().lower() for x in str(g_str).replace('&', ',').split(',') if x.strip())

def parse_cast_set(row):
    return set(str(row[col]).strip().lower() for col in ['Star1', 'Star2', 'Star3', 'Star4'] if str(row[col]).strip())

def load_data_and_train_model():
    global df_movies, cosine_sim_matrix, overview_sim_matrix, all_unique_genres, all_unique_otts
    
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset file {DATASET_PATH} not found!")

    print("Loading Indian Multi-OTT Dataset...")
    df = pd.read_csv(DATASET_PATH)
    
    # Fill missing values
    df['Overview'] = df['Overview'].fillna('')
    df['Genre'] = df['Genre'].fillna('Drama')
    df['Media_Type'] = df['Media_Type'].fillna('Movie')
    df['Series_Title'] = df['Series_Title'].fillna('Untitled')
    df['IMDB_Rating'] = pd.to_numeric(df['IMDB_Rating'], errors='coerce').fillna(7.0)
    df['Released_Year'] = pd.to_numeric(df['Released_Year'], errors='coerce').fillna(2023).astype(int)
    df['No_of_Votes'] = pd.to_numeric(df['No_of_Votes'], errors='coerce').fillna(1000)
    df['Poster_Link'] = df['Poster_Link'].fillna('')
    df['Runtime'] = df['Runtime'].fillna('')
    df['Director'] = df['Director'].fillna('')
    df['Star1'] = df['Star1'].fillna('')
    df['Star2'] = df['Star2'].fillna('')
    df['Star3'] = df['Star3'].fillna('')
    df['Star4'] = df['Star4'].fillna('')
    df['OTT_Platform'] = df['OTT_Platform'].fillna('')
    df['IMDb_ID'] = df['IMDb_ID'].fillna('')

    # Assign integer ID
    df['id'] = df.index

    # Parse OTT Platforms
    df['OTT_Parsed'] = df['OTT_Platform'].apply(parse_ott_platforms)

    # Extract all unique OTTs across dataset
    ott_set = set()
    for ott_list in df['OTT_Parsed']:
        for p in ott_list:
            ott_set.add(p)
    all_unique_otts = sorted(list(ott_set))

    # Extract all unique Genres
    genre_set = set()
    for g_str in df['Genre']:
        for g in g_str.split(','):
            g_clean = g.strip()
            if g_clean:
                genre_set.add(g_clean)
    all_unique_genres = sorted(list(genre_set))

    # Pre-parse genre sets & cast sets for high-performance scoring
    df['genre_set'] = df['Genre'].apply(parse_genres_set)
    df['cast_set'] = df.apply(parse_cast_set, axis=1)

    print(f"Building TF-IDF Story Matrix for {len(df)} titles...")
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
    overview_matrix = tfidf.fit_transform(df['Overview'])

    print("Computing Story Cosine Similarity Matrix...")
    overview_sim_matrix = linear_kernel(overview_matrix, overview_matrix)

    df_movies = df
    print("Dataset & Recommendation Engine Initialized Successfully!")
    init_db()

# Helper to format movie item dictionary
def format_movie_item(row, similarity_score=None):
    ott_list = row['OTT_Parsed']
    title = row['Series_Title']
    
    # Compute streaming links mapping
    ott_links = []
    for platform in ott_list:
        link = get_ott_direct_link(platform, title)
        badge = get_platform_badge_info(platform)
        ott_links.append({
            "platform": platform,
            "url": link,
            "badge": badge
        })

    primary_ott = ott_list[0] if len(ott_list) > 0 else "CineMate"
    primary_link = get_ott_direct_link(primary_ott, title) if len(ott_list) > 0 else "https://www.google.com"
    primary_badge = get_platform_badge_info(primary_ott)

    cast_list = [c for c in [row['Star1'], row['Star2'], row['Star3'], row['Star4']] if c]

    genre_list = [g.strip() for g in str(row['Genre']).split(',') if g.strip()]

    item = {
        "id": int(row['id']),
        "title": row['Series_Title'],
        "poster": row['Poster_Link'],
        "year": int(row['Released_Year']),
        "runtime": row['Runtime'],
        "genre": row['Genre'],
        "genre_list": genre_list,
        "rating": round(float(row['IMDB_Rating']), 1),
        "overview": row['Overview'],
        "director": row['Director'],
        "cast": cast_list,
        "votes": int(row['No_of_Votes']),
        "media_type": row['Media_Type'],
        "imdb_id": row['IMDb_ID'],
        "ott_platform_raw": row['OTT_Platform'],
        "ott_platforms": ott_list,
        "ott_links": ott_links,
        "primary_ott": primary_ott,
        "primary_link": primary_link,
        "primary_badge": primary_badge
    }

    if similarity_score is not None:
        # Match score calculation
        match_pct = int(min(99, max(65, similarity_score * 100)))
        item["match_score"] = f"{match_pct}% Match"
        item["similarity"] = round(float(similarity_score), 4)

    return item

# Routes
@app.route('/')
def home():
    return render_template('index.html')

# Authentication API Routes
@app.route('/api/auth/register', methods=['POST'])
def register_user():
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    email = data.get('email', '').strip().lower()
    password = data.get('password', '').strip()

    if not name or not email or not password:
        return jsonify({"error": "Name, email, and password are required"}), 400

    conn = get_db_connection()
    cursor = conn.cursor()

    # Check if email exists
    cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
    if cursor.fetchone():
        conn.close()
        return jsonify({"error": "Account with this email already exists. Please Sign In instead!"}), 400

    # Hash password and insert
    pwd_hash = generate_password_hash(password)
    cursor.execute("INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)", (name, email, pwd_hash))
    conn.commit()

    user_id = cursor.lastrowid
    conn.close()

    user_data = {"id": user_id, "name": name, "email": email}
    return jsonify({"message": "Registration successful", "user": user_data})

@app.route('/api/auth/login', methods=['POST'])
def login_user():
    data = request.get_json() or {}
    email = data.get('email', '').strip().lower()
    password = data.get('password', '').strip()

    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
    user_row = cursor.fetchone()
    conn.close()

    if not user_row:
        return jsonify({"error": "No account found with this email. Please Sign Up first!"}), 404

    if not check_password_hash(user_row['password_hash'], password):
        return jsonify({"error": "Incorrect password. Please try again!"}), 401

    user_data = {
        "id": user_row['id'],
        "name": user_row['name'],
        "email": user_row['email']
    }
    return jsonify({"message": "Login successful", "user": user_data})

@app.route('/api/auth/me', methods=['GET'])
def get_current_user():
    user_id = request.args.get('user_id')
    if not user_id:
        return jsonify({"error": "User ID required"}), 400

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return jsonify({"error": "User not found"}), 404

    return jsonify({"user": {"id": row['id'], "name": row['name'], "email": row['email']}})

# User Watchlist API Routes
@app.route('/api/watchlist', methods=['GET'])
def get_user_watchlist():
    user_id = request.args.get('user_id')
    if not user_id:
        return jsonify({"watchlist": []})

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT movie_id FROM user_watchlist WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
    rows = cursor.fetchall()
    conn.close()

    movie_ids = [r['movie_id'] for r in rows]
    watchlist_items = []
    for m_id in movie_ids:
        if 0 <= m_id < len(df_movies):
            watchlist_items.append(format_movie_item(df_movies.iloc[m_id]))

    return jsonify({"user_id": int(user_id), "watchlist": watchlist_items})

@app.route('/api/watchlist/toggle', methods=['POST'])
def toggle_user_watchlist():
    data = request.get_json() or {}
    user_id = data.get('user_id')
    movie_id = data.get('movie_id')

    if user_id is None or movie_id is None:
        return jsonify({"error": "user_id and movie_id required"}), 400

    conn = get_db_connection()
    cursor = conn.cursor()

    # Check if already in watchlist
    cursor.execute("SELECT id FROM user_watchlist WHERE user_id = ? AND movie_id = ?", (user_id, movie_id))
    row = cursor.fetchone()

    if row:
        cursor.execute("DELETE FROM user_watchlist WHERE user_id = ? AND movie_id = ?", (user_id, movie_id))
        is_added = False
    else:
        cursor.execute("INSERT INTO user_watchlist (user_id, movie_id) VALUES (?, ?)", (user_id, movie_id))
        is_added = True

    conn.commit()

    # Fetch updated list
    cursor.execute("SELECT movie_id FROM user_watchlist WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
    updated_rows = cursor.fetchall()
    conn.close()

    movie_ids = [r['movie_id'] for r in updated_rows]
    watchlist_items = [format_movie_item(df_movies.iloc[m_id]) for m_id in movie_ids if 0 <= m_id < len(df_movies)]

    return jsonify({"added": is_added, "watchlist": watchlist_items})

@app.route('/api/stats', methods=['GET'])
def get_stats():
    movies_count = int((df_movies['Media_Type'] == 'Movie').sum())
    series_count = int((df_movies['Media_Type'] == 'TV / Web Series').sum())
    return jsonify({
        "total_titles": len(df_movies),
        "movies_count": movies_count,
        "series_count": series_count,
        "total_platforms": len(all_unique_otts),
        "platforms": all_unique_otts,
        "genres": all_unique_genres
    })

@app.route('/api/movies', methods=['GET'])
def get_movies():
    ott_filter = request.args.get('ott', '').strip()
    media_filter = request.args.get('media_type', '').strip()
    genre_filter = request.args.get('genre', '').strip()
    search_query = request.args.get('search', '').strip().lower()
    sort_by = request.args.get('sort', 'rating')
    page = int(request.args.get('page', 1))
    limit = int(request.args.get('limit', 24))

    filtered_df = df_movies.copy()

    # Filter by OTT platform
    if ott_filter and ott_filter.lower() != 'all':
        ott_lower = ott_filter.lower()
        filtered_df = filtered_df[filtered_df['OTT_Parsed'].apply(
            lambda platforms: any(ott_lower in p.lower() for p in platforms)
        )]

    # Filter by Media Type
    if media_filter and media_filter.lower() != 'all':
        if media_filter.lower() in ['movie', 'movies']:
            filtered_df = filtered_df[filtered_df['Media_Type'].str.lower() == 'movie']
        elif media_filter.lower() in ['tv', 'series', 'web series', 'tv / web series']:
            filtered_df = filtered_df[filtered_df['Media_Type'].str.lower() == 'tv / web series']

    # Filter by Genre
    if genre_filter and genre_filter.lower() != 'all':
        filtered_df = filtered_df[filtered_df['Genre'].str.lower().str.contains(genre_filter.lower())]

    # Search Query
    if search_query:
        filtered_df = filtered_df[
            filtered_df['Series_Title'].str.lower().str.contains(search_query) |
            filtered_df['Overview'].str.lower().str.contains(search_query) |
            filtered_df['Genre'].str.lower().str.contains(search_query) |
            filtered_df['Director'].str.lower().str.contains(search_query) |
            filtered_df['Star1'].str.lower().str.contains(search_query)
        ]

    # Sorting
    if sort_by == 'votes':
        filtered_df = filtered_df.sort_values(by='No_of_Votes', ascending=False)
    elif sort_by == 'year':
        filtered_df = filtered_df.sort_values(by='Released_Year', ascending=False)
    elif sort_by == 'title':
        filtered_df = filtered_df.sort_values(by='Series_Title', ascending=True)
    else: # rating
        filtered_df = filtered_df.sort_values(by=['IMDB_Rating', 'No_of_Votes'], ascending=[False, False])

    total_items = len(filtered_df)
    total_pages = int(np.ceil(total_items / limit)) if total_items > 0 else 1
    page = max(1, min(page, total_pages))
    start_idx = (page - 1) * limit
    end_idx = start_idx + limit

    paged_df = filtered_df.iloc[start_idx:end_idx]
    movies_list = [format_movie_item(row) for _, row in paged_df.iterrows()]

    return jsonify({
        "total": total_items,
        "page": page,
        "limit": limit,
        "pages": total_pages,
        "movies": movies_list
    })

@app.route('/api/movie/<int:movie_id>', methods=['GET'])
def get_movie_detail(movie_id):
    if movie_id < 0 or movie_id >= len(df_movies):
        return jsonify({"error": "Movie not found"}), 404
        
    row = df_movies.iloc[movie_id]
    item = format_movie_item(row)
    return jsonify(item)

@app.route('/api/recommend/<int:movie_id>', methods=['GET'])
def get_recommendations(movie_id):
    if movie_id < 0 or movie_id >= len(df_movies):
        return jsonify({"error": "Movie ID invalid"}), 404

    target_row = df_movies.iloc[movie_id]
    target_genres = target_row['genre_set']
    target_director = target_row['Director'].lower()
    target_cast = target_row['cast_set']
    target_media = target_row['Media_Type']

    scores = []
    for idx in range(len(df_movies)):
        if idx == movie_id:
            continue

        cand = df_movies.iloc[idx]
        
        # 1. Genre Match Score (Highest Weight: Jaccard & Target Overlap)
        cand_genres = cand['genre_set']
        if target_genres and cand_genres:
            intersection = target_genres.intersection(cand_genres)
            union = target_genres.union(cand_genres)
            jaccard = len(intersection) / len(union)
            overlap_target = len(intersection) / len(target_genres)
            genre_score = 0.5 * jaccard + 0.5 * overlap_target
        else:
            genre_score = 0.0

        # 2. Overview / Story Similarity (TF-IDF Cosine Similarity)
        overview_score = float(overview_sim_matrix[movie_id, idx])

        # 3. Director & Cast Similarity (Supporting Factors)
        cand_dir = cand['Director'].lower()
        dir_match = 1.0 if target_director and cand_dir and (target_director in cand_dir or cand_dir in target_director) else 0.0
        cand_cast = cand['cast_set']
        cast_intersect = len(target_cast.intersection(cand_cast)) if target_cast else 0
        cast_score = cast_intersect / max(1, len(target_cast)) if target_cast else 0.0
        people_score = 0.6 * dir_match + 0.4 * cast_score

        # 4. Media Type Affinity (Prefer same media type, allow cross-type if highly similar)
        media_affinity = 1.0 if target_media == cand['Media_Type'] else 0.85

        # 5. Composite Final Score Calculation
        final_score = (0.50 * genre_score + 0.35 * overview_score + 0.15 * people_score) * media_affinity

        # 6. Minimum Similarity Threshold (Filter out obviously unrelated titles)
        if final_score >= 0.12:
            scores.append((idx, final_score))

    # Rank descending by composite score
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[:6]

    recommendations = []
    for idx, score in scores:
        rec_row = df_movies.iloc[idx]
        recommendations.append(format_movie_item(rec_row, similarity_score=score))

    return jsonify({
        "source_id": movie_id,
        "source_title": df_movies.iloc[movie_id]['Series_Title'],
        "recommendations": recommendations
    })

@app.route('/api/top10', methods=['GET'])
def get_top_10():
    top_df = df_movies.sort_values(by=['IMDB_Rating', 'No_of_Votes'], ascending=[False, False]).head(10)
    top_10_list = []
    for rank, (_, row) in enumerate(top_df.iterrows(), 1):
        item = format_movie_item(row)
        item['rank'] = rank
        top_10_list.append(item)
        
    return jsonify({
        "top_10": top_10_list
    })

@app.route('/api/genres', methods=['GET'])
def get_genres():
    genre_collections = {}
    key_genres = ["Action", "Comedy", "Drama", "Crime", "Mystery & Thriller", "Romance", "Science-Fiction", "Horror"]
    
    for g in key_genres:
        matched = df_movies[df_movies['Genre'].str.contains(g, case=False, na=False)]
        top_matched = matched.sort_values(by='IMDB_Rating', ascending=False).head(8)
        genre_collections[g] = [format_movie_item(row) for _, row in top_matched.iterrows()]

    return jsonify({
        "all_genres": all_unique_genres,
        "collections": genre_collections
    })

# Auto-initialize model on module load for Vercel / WSGI serverless execution
if df_movies is None:
    try:
        load_data_and_train_model()
    except Exception as e:
        print(f"Error initializing CineMate engine: {e}")

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
