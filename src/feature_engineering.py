from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import hstack
import os
import pandas as pd

os.makedirs("models", exist_ok=True)

# Load Clean Dataset
df = pd.read_csv("data/processed/spotify_clean.csv")

# =========================
# Separate Multiple Artists
# =========================

# Create a copy to avoid modifying the original dataset
artist_df = df.copy()

# Split multiple artists and create one row per artist
artist_df['artists'] = artist_df['artists'].str.split(';')

artist_df = artist_df.explode('artists')

# Remove leading/trailing spaces
artist_df['artists'] = artist_df['artists'].str.strip()

# Remove empty artist names
artist_df = artist_df[
    artist_df['artists'].notna() &
    (artist_df['artists'] != '')
]

print("\nDataset after separating artists:")
print(artist_df.shape)

print("\nExample of separated artists:")
print(artist_df[['artists', 'track_genre']].head(10))

print("Dataset Shape:")
print(df.shape)


# Count Unique Artists
# print("\nUnique Artists:")
# print(df['artists'].nunique())


# Aggregate Numerical Features by Artist
artist_profiles = artist_df.groupby('artists').agg({
    'danceability': 'mean',
    'energy': 'mean',
    'loudness': 'mean',
    'acousticness': 'mean',
    'instrumentalness': 'mean',
    'valence': 'mean',
    'tempo': 'mean'
}).reset_index()

print("\nArtist Profiles Shape:")
print(artist_profiles.shape)

print("\nFirst 5 Artist Profiles:")
print(artist_profiles.head())

# Create Artist Genre Profiles
artist_genres = artist_df.groupby('artists')['track_genre'] \
                  .apply(lambda x: ' '.join(x.unique())) \
                  .reset_index()

print("\nArtist Genres Shape:")
print(artist_genres.shape)

print(artist_genres.head())


artist_data = pd.merge(
    artist_profiles,
    artist_genres,
    on='artists'
)

print("\nFinal Artist Dataset Shape:")
print(artist_data.shape)

artist_data.to_csv(
    "data/processed/artist_profiles.csv",
    index=False
)

print("Artist profiles saved successfully.")
print(artist_data.head())



# =========================
# TF-IDF Genre Vectorization
# =========================

tfidf = TfidfVectorizer()

genre_matrix = tfidf.fit_transform(
    artist_data['track_genre']
)

print("\nGenre Matrix Shape:")
print(genre_matrix.shape)

print("\nNumber of Genre Features:")
print(len(tfidf.get_feature_names_out()))

with open(
    "models/tfidf_vectorizer.pkl",
    "wb"
) as f:
    pickle.dump(tfidf, f)

print("TF-IDF model saved.")


# =========================
# Min-Max Scaling
# =========================

audio_features = artist_data[
    [
        'danceability',
        'energy',
        'loudness',
        'acousticness',
        'instrumentalness',
        'valence',
        'tempo'
    ]
]

scaler = MinMaxScaler()

scaled_audio = scaler.fit_transform(
    audio_features
)

print("\nScaled Audio Shape:")
print(scaled_audio.shape)

# Save scaler

with open(
    "models/scaler.pkl",
    "wb"
) as f:
    pickle.dump(
        scaler,
        f
    )

print("Scaler saved.")

# =========================
# Final Feature Matrix
# =========================

final_features = hstack(
    [
        scaled_audio * 5,
        genre_matrix
    ]
).tocsr()

print(
    "\nFinal Feature Matrix Shape:"
)

print(
    final_features.shape
)

with open(
    "models/final_features.pkl",
    "wb"
) as f:
    pickle.dump(
        final_features,
        f
    )

print(
    "Final feature matrix saved."
)

artist_data[
    ['artists']
].to_csv(
    "data/processed/artist_names.csv",
    index=False
)

print(
    "Artist names saved."
)