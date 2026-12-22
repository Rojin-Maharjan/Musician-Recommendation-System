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

# ==========================================
# FEATURE IMPORTANCE (NORMALIZED VARIABILITY)
# ==========================================

artist_data = pd.read_csv(
    "data/processed/artist_profiles.csv"
)

audio_features = [
    'danceability',
    'energy',
    'loudness',
    'acousticness',
    'instrumentalness',
    'valence',
    'tempo'
]

# Extract audio features
feature_data = artist_data[audio_features].copy()

# Convert values to numeric
feature_data = feature_data.apply(
    pd.to_numeric,
    errors='coerce'
)

# Remove missing values
feature_data = feature_data.dropna()

# Normalize each feature using Min-Max normalization
normalized_features = (
    feature_data - feature_data.min()
) / (
    feature_data.max() - feature_data.min()
)

# Calculate standard deviation after normalization
feature_importance = (
    normalized_features.std()
    .sort_values(ascending=False)
)

# Create visualization
plt.figure(figsize=(11, 6))

bars = plt.bar(
    feature_importance.index,
    feature_importance.values
)

# Add values above bars
for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f'{height:.3f}',
        ha='center',
        va='bottom',
        fontsize=10
    )

plt.title(
    "Relative Variability of Audio Features",
    fontsize=16,
    pad=20
)

plt.xlabel(
    "Audio Features",
    fontsize=12
)

plt.ylabel(
    "Normalized Standard Deviation",
    fontsize=12
)

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    "visualizations/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()

print("\nAll visualizations saved successfully in the 'visualizations' folder.")