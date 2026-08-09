import os
import json
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ott_utils import parse_ott_platforms, get_ott_direct_link, get_platform_badge_info

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# Global variables for dataset and recommendation model
DATASET_PATH = 'combined_movies_tv_india_ott_5k.csv'
df_movies = None
cosine_sim_matrix = None
all_unique_genres = []
all_unique_otts = []

def load_data_and_train_model():
    global df_movies, cosine_sim_matrix, all_unique_genres, all_unique_otts
    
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

    # Combine text features for Scikit-learn TF-IDF Vectorizer
    df['combined_text'] = (
        df['Series_Title'] + " " +
        df['Genre'] + " " +
        df['Media_Type'] + " " +
        df['Overview'] + " " +
        df['Director'] + " " +
        df['Star1'] + " " + df['Star2']
    )

    print(f"Building TF-IDF Matrix for {len(df)} titles...")
    tfidf = TfidfVectorizer(stop_words='english', min_df=1)
    tfidf_matrix = tfidf.fit_transform(df['combined_text'])

    print("Computing Cosine Similarity Matrix...")
    cosine_sim_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)

    df_movies = df
    print("Dataset & Recommendation Engine Initialized Successfully!")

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

    primary_ott = ott_list[0] if len(ott_list) > 0 else "StreamPulse"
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
    sort_by = request.args.get('sort', 'rating') # rating, votes, year, title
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

    # Calculate similarity scores for target index
    sim_scores = list(enumerate(cosine_sim_matrix[movie_id]))
    # Sort by highest score
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    # Exclude self and pick top 6
    sim_scores = [s for s in sim_scores if s[0] != movie_id][:6]

    recommendations = []
    for idx, score in sim_scores:
        rec_row = df_movies.iloc[idx]
        recommendations.append(format_movie_item(rec_row, similarity_score=score))

    return jsonify({
        "source_id": movie_id,
        "source_title": df_movies.iloc[movie_id]['Series_Title'],
        "recommendations": recommendations
    })

@app.route('/api/top10', methods=['GET'])
def get_top_10():
    # Sort top titles by highest IMDb rating and vote popularity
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

if __name__ == '__main__':
    load_data_and_train_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
