import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create visualization folder
os.makedirs("visualizations", exist_ok=True)

# Load dataset
df = pd.read_csv("data/processed/spotify_clean.csv")

# =========================
# Top 10 Music Genres
# =========================
top_genres = df['track_genre'].value_counts().head(10)

plt.figure(figsize=(10, 6))
top_genres.plot(kind='bar')
plt.title("Top 10 Music Genres")
plt.xlabel("Genre")
plt.ylabel("Number of Tracks")
plt.tight_layout()

plt.savefig(
    "visualizations/top_10_music_genres.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =========================
# Top 10 Artists
# =========================
top_artists = df['artists'].value_counts().head(10)

plt.figure(figsize=(10, 6))
top_artists.plot(kind='bar')
plt.title("Top 10 Artists by Track Count")
plt.xlabel("Artist")
plt.ylabel("Tracks")
plt.tight_layout()

plt.savefig(
    "visualizations/top_10_artists.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =========================
# Popularity Distribution
# =========================
plt.figure(figsize=(10, 6))

df['popularity'].hist(bins=30)

plt.title("Popularity Distribution")
plt.xlabel("Popularity")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "visualizations/popularity_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =========================
# Correlation Heatmap
# =========================
features = [
    'danceability',
    'energy',
    'loudness',
    'acousticness',
    'instrumentalness',
    'valence',
    'tempo'
]

plt.figure(figsize=(10, 8))

sns.heatmap(
    df[features].corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Audio Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    "visualizations/audio_feature_correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =========================
# Danceability Distribution
# =========================
plt.figure(figsize=(10, 6))

df['danceability'].hist(bins=30)

plt.title("Danceability Distribution")
plt.xlabel("Danceability")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "visualizations/danceability_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =========================
# Energy vs Danceability
# =========================
plt.figure(figsize=(10, 6))

plt.scatter(
    df['danceability'],
    df['energy'],
    alpha=0.3
)

plt.title("Danceability vs Energy")
plt.xlabel("Danceability")
plt.ylabel("Energy")
plt.tight_layout()

plt.savefig(
    "visualizations/energy_vs_danceability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =========================
# Explicit vs Non-Explicit
# =========================
explicit_counts = df['explicit'].value_counts()

plt.figure(figsize=(6, 6))

explicit_counts.plot(
    kind='pie',
    autopct='%1.1f%%'
)

plt.title("Explicit vs Non-Explicit Tracks")
plt.ylabel("")

plt.savefig(
    "visualizations/explicit_vs_non_explicit_tracks.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =========================
# Artist Dataset Summary
# =========================
artist_data = pd.read_csv(
    "data/processed/artist_profiles.csv"
)

print("\nArtist Dataset Summary:")
print(artist_data.describe())

# Artist Average Danceability
plt.figure(figsize=(10, 6))

artist_data['danceability'].hist(bins=30)

plt.title("Artist Average Danceability")
plt.xlabel("Average Danceability")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "visualizations/artist_average_danceability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Feature Importance (Variability Analysis)

artist_data = pd.read_csv(
    "data/processed/artist_profiles.csv"
)

feature_importance = artist_data[
    [
        'danceability',
        'energy',
        'loudness',
        'acousticness',
        'instrumentalness',
        'valence',
        'tempo'
    ]
].std().sort_values(ascending=False)

plt.figure(figsize=(10,6))

feature_importance.plot(kind='bar')

plt.title(
    "Feature Importance Based on Variability"
)
plt.xlabel("Audio Features")
plt.ylabel("Standard Deviation")

plt.tight_layout()

plt.savefig(
    "visualizations/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


labels = [
    'Original Dataset',
    'After Cleaning'
]

values = [
    114000,
    113549
]

plt.figure(figsize=(8,5))

plt.bar(labels, values)

plt.title(
    "Dataset Size Before and After Preprocessing"
)
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    "visualizations/preprocessing_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nAll visualizations saved successfully in the 'visualizations' folder.")