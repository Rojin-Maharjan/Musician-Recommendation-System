import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/spotify_clean.csv")

# Top 10 Music Genres
top_genres = df['track_genre'].value_counts().head(10)

plt.figure(figsize=(10,6))
top_genres.plot(kind='bar')
plt.title("Top 10 Music Genres")
plt.xlabel("Genre")
plt.ylabel("Number of Tracks")
plt.tight_layout()
plt.show()

# Top 10 Artists by Track Count
top_artists = df['artists'].value_counts().head(10)

plt.figure(figsize=(10,6))
top_artists.plot(kind='bar')
plt.title("Top 10 Artists by Track Count")
plt.xlabel("Artist")
plt.ylabel("Tracks")
plt.tight_layout()
plt.show()

# Popularity Distribution
plt.figure(figsize=(10,6))

df['popularity'].hist(bins=30)

plt.title("Popularity Distribution")
plt.xlabel("Popularity")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Audio Feature Correlation Heatmap
import seaborn as sns

features = [
    'danceability',
    'energy',
    'loudness',
    'acousticness',
    'instrumentalness',
    'valence',
    'tempo'
]

plt.figure(figsize=(10,8))

sns.heatmap(
    df[features].corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Audio Feature Correlation Matrix")
plt.tight_layout()
plt.show()

# Danceability Distribution
plt.figure(figsize=(10,6))

df['danceability'].hist(bins=30)

plt.title("Danceability Distribution")
plt.xlabel("Danceability")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Energy Vs Danceability
plt.figure(figsize=(10,6))

plt.scatter(
    df['danceability'],
    df['energy'],
    alpha=0.3
)

plt.title("Danceability vs Energy")
plt.xlabel("Danceability")
plt.ylabel("Energy")
plt.tight_layout()
plt.show()

# Explicit vs Non-Explicit Tracks
explicit_counts = df['explicit'].value_counts()

plt.figure(figsize=(6,6))

explicit_counts.plot(kind='pie', autopct='%1.1f%%')

plt.title("Explicit vs Non-Explicit Tracks")
plt.ylabel("")
plt.show()

# Artist profile dataset summary
artist_data = pd.read_csv(
    "data/processed/artist_profiles.csv"
)

print(artist_data.describe())

artist_data['danceability'].hist(bins=30)
plt.title("Artist Average Danceability")
plt.show()