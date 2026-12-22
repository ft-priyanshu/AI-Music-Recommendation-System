# 🎵 AI Music Recommendation System — Clean Console Edition
# Author: Priyanshu Sadawarti

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import NearestNeighbors
from prettytable import PrettyTable
import joblib
from colorama import Fore, Style

# ────────────────────────────────
# Load and Prepare Dataset
# ────────────────────────────────
music = pd.read_csv(r"C:\Users\dchan\PycharmProjects\PythonProject\music.csv", encoding='latin1')

music.columns = music.columns.str.strip().str.title()

music = music.dropna(subset=['Song'])
music.fillna({
    'Artist': 'Unknown',
    'Genre': 'Unknown',
    'Mood': 'Unknown',
    'Tempo': 'Medium',
    'Language': 'Unknown'
}, inplace=True)

# Tempo mapping (convert Slow/Medium/Fast to numeric BPM)
tempo_map = {'Slow': 60, 'Medium': 100, 'Fast': 140}
music['Tempo_num'] = music['Tempo'].map(lambda x: tempo_map.get(str(x).strip(), 100))

# ────────────────────────────────
# Feature Engineering
# ────────────────────────────────
categorical_cols = ['Genre', 'Mood', 'Language']
numeric_cols = ['Tempo_num']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ('num', StandardScaler(), numeric_cols),
    ]
)

X = preprocessor.fit_transform(music)
nn = NearestNeighbors(n_neighbors=6, metric='cosine')
nn.fit(X)

song_to_idx = {name.lower(): idx for idx, name in enumerate(music['Song'].values)}

# ────────────────────────────────
# Recommendation Function
# ────────────────────────────────
def recommend(song_name, top_k=5, language_filter=None):
    song_name = song_name.lower()
    if song_name not in song_to_idx:
        print(Fore.RED + f"\n⚠️  Song '{song_name}' not found in database." + Style.RESET_ALL)
        return []

    idx = song_to_idx[song_name]
    vec = X[idx].reshape(1, -1)
    distances, indices = nn.kneighbors(vec, n_neighbors=top_k + 1)

    recs = []
    for dist, i in zip(distances[0][1:], indices[0][1:]):  # Skip same song
        if language_filter and music.iloc[i]['Language'].strip().lower() != language_filter.strip().lower():
            continue
        recs.append({
            'Song': music.iloc[i]['Song'],
            'Artist': music.iloc[i]['Artist'],
            'Mood': music.iloc[i]['Mood'],
            'Tempo': music.iloc[i]['Tempo'],
            'Language': music.iloc[i]['Language'],
            'Genre': music.iloc[i]['Genre'],
            'Similarity': round(float(1 - dist), 3)
        })
    return recs

# ────────────────────────────────
# User Interaction
# ────────────────────────────────
print(Fore.CYAN + "\n🎶 AI MUSIC RECOMMENDER 🎶" + Style.RESET_ALL)
print("Type a song name to get recommendations, or type 'exit' to quit.\n")

while True:
    user_input = input("🎵 Enter a song name: ").strip()
    if user_input.lower() == 'exit':
        print(Fore.MAGENTA + "\n👋 Exiting Music Recommender. Have a great day!" + Style.RESET_ALL)
        break

    recommendations = recommend(user_input, top_k=5)
    if not recommendations:
        continue

    print(Fore.YELLOW + f"\nTop Recommendations for '{user_input.title()}':\n" + Style.RESET_ALL)
    table = PrettyTable(["Song", "Artist", "Mood", "Tempo", "Language", "Genre", "Similarity"])
    for r in recommendations:
        table.add_row([r['Song'], r['Artist'], r['Mood'], r['Tempo'], r['Language'], r['Genre'], r['Similarity']])
    print(table)

# ────────────────────────────────
# Save Model Files
# ────────────────────────────────
joblib.dump(preprocessor, "music_preprocessor.joblib")
joblib.dump(nn, "music_nn_model.joblib")
joblib.dump(song_to_idx, "song_to_idx.joblib")
