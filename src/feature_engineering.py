import pandas as pd

# Load Clean Dataset
df = pd.read_csv("data/processed/spotify_clean.csv")

print("Dataset Shape:")
print(df.shape)


# Count Unique Artists
# print("\nUnique Artists:")
# print(df['artists'].nunique())


# Aggregate Numerical Features by Artist
artist_profiles = df.groupby('artists').agg({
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
artist_genres = df.groupby('artists')['track_genre'] \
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

print(artist_data.head())