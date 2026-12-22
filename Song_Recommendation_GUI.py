# 🎵 AI Music Recommendation System — Tkinter GUI (Final YouTube Enhanced Version)
# Author: Priyanshu Sadawarti

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
import tkinter as tk
from tkinter import ttk, messagebox
import webbrowser

# ───────────────────────────────
# Load & Preprocess Dataset
# ───────────────────────────────
music = pd.read_csv("music.csv", encoding="latin1")
music.columns = music.columns.str.strip().str.title()
music = music.dropna(subset=['Song'])

music.fillna({
    'Artist': 'Unknown',
    'Genre': 'Unknown',
    'Mood': 'Unknown',
    'Tempo': 'Medium',
    'Language': 'Unknown'
}, inplace=True)

tempo_map = {'Slow': 60, 'Medium': 100, 'Fast': 140}
music['Tempo_num'] = music['Tempo'].map(lambda x: tempo_map.get(str(x).strip(), 100))

categorical_cols = ['Genre', 'Mood', 'Language']
numeric_cols = ['Tempo_num']

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
    ('num', StandardScaler(), numeric_cols)
])

X = preprocessor.fit_transform(music)
nn = NearestNeighbors(n_neighbors=6, metric='cosine')
nn.fit(X)

song_to_idx = {name.lower(): idx for idx, name in enumerate(music['Song'].values)}

# ───────────────────────────────
# Recommendation Logic
# ───────────────────────────────
def recommend(song_name, top_k=5):
    song_name = song_name.lower()
    if song_name not in song_to_idx:
        return None
    idx = song_to_idx[song_name]
    vec = X[idx].reshape(1, -1)
    distances, indices = nn.kneighbors(vec, n_neighbors=top_k + 1)
    recs = []
    for dist, i in zip(distances[0][1:], indices[0][1:]):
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

# ───────────────────────────────
# GUI Functions
# ───────────────────────────────
def update_suggestions(event=None):
    typed = entry_song.get().lower()
    listbox_songs.delete(0, tk.END)
    if typed:
        matches = [s for s in song_to_idx.keys() if typed in s]
        for m in matches[:10]:
            listbox_songs.insert(tk.END, m.title())

def fill_entry(event):
    selection = listbox_songs.get(tk.ANCHOR)
    entry_song.delete(0, tk.END)
    entry_song.insert(0, selection)
    listbox_songs.delete(0, tk.END)
    get_recommendations()

def play_on_youtube(song, artist):
    query = f"{song} {artist} official audio"
    url = f"https://www.youtube.com/results?search_query={query.replace(' ', '+')}"
    webbrowser.open(url)

def get_recommendations():
    song = entry_song.get().strip()
    if not song:
        messagebox.showwarning("Input Error", "Please enter a song name!")
        return
    recs = recommend(song)
    if recs is None:
        messagebox.showerror("Not Found", f"'{song}' not found in the dataset!")
        return

    # Clear previous results
    for widget in frame_results.winfo_children():
        widget.destroy()

    # Display new recommendations
    for idx, r in enumerate(recs):
        row = tk.Frame(frame_results, bg="#2e2e2e")
        row.pack(fill="x", pady=3)

        label_text = f"🎵 {r['Song']} — {r['Artist']} | {r['Genre']} | {r['Mood']} | {r['Tempo']} | Similarity: {r['Similarity']}"
        lbl = tk.Label(row, text=label_text, fg="white", bg="#2e2e2e", font=("Segoe UI", 10))
        lbl.pack(side="left", padx=10)

        btn_play = tk.Button(row, text="▶ Play", font=("Segoe UI", 9, "bold"),
                             bg="#4a90e2", fg="white", relief="flat", cursor="hand2",
                             command=lambda s=r['Song'], a=r['Artist']: play_on_youtube(s, a))
        btn_play.pack(side="right", padx=10)

# ───────────────────────────────
# Tkinter Window Setup (Dark Theme)
# ───────────────────────────────
root = tk.Tk()
root.title("🎧 AI Music Recommendation System")
root.geometry("950x650")
root.configure(bg="#1e1e1e")
root.resizable(False, False)

style = ttk.Style()
style.theme_use("clam")

title_label = tk.Label(root, text="🎶 AI Music Recommendation System 🎶",
                       font=("Segoe UI", 16, "bold"), fg="#4a90e2", bg="#1e1e1e")
title_label.pack(pady=10)

frame_input = tk.Frame(root, bg="#1e1e1e")
frame_input.pack(pady=5)

entry_song = tk.Entry(frame_input, font=("Segoe UI", 12), width=45)
entry_song.grid(row=0, column=0, padx=10)
entry_song.bind("<KeyRelease>", update_suggestions)

btn_recommend = tk.Button(frame_input, text="Get Recommendations",
                          font=("Segoe UI", 11, "bold"),
                          bg="#4a90e2", fg="white",
                          command=get_recommendations)
btn_recommend.grid(row=0, column=1, padx=5)

listbox_songs = tk.Listbox(root, width=60, height=7, font=("Segoe UI", 10),
                           bg="#2e2e2e", fg="white", highlightthickness=0,
                           selectbackground="#4a90e2", relief="flat")
listbox_songs.pack(pady=5)
listbox_songs.bind("<Double-Button-1>", fill_entry)

# Results section
frame_results = tk.Frame(root, bg="#1e1e1e")
frame_results.pack(pady=10, fill="both", expand=True)

footer = tk.Label(root, text="Made with ❤️ by Priyanshu Sadawarti",
                  fg="#777", bg="#1e1e1e", font=("Segoe UI", 9))
footer.pack(side="bottom", pady=5)

root.mainloop()
