import os
import pickle
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from scipy.sparse import hstack


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("\nMusify MUSIC RECOMMENDATION SYSTEM")
print("=" * 60)


# ==========================================================
# 2. LOAD CLEAN DATASET
# ==========================================================

dataset_path = DATA_DIR / "train_tracks.csv"

if not dataset_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {dataset_path}"
    )

df = pd.read_csv(dataset_path)

print("\nOriginal Dataset Shape:")
print(df.shape)


# ==========================================================
# 3. DEFINE AUDIO FEATURES
# ==========================================================

audio_columns = [
    'danceability',
    'energy',
    'loudness',
    'acousticness',
    'instrumentalness',
    'valence',
    'tempo'
]


# ==========================================================
# 4. HANDLE MISSING NUMERICAL VALUES
# ==========================================================

print("\nHandling Missing Numerical Values")

for column in audio_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors='coerce'
    )

    missing_before = df[column].isnull().sum()

    if missing_before > 0:

        mean_value = df[column].mean()

        if pd.isna(mean_value):
            mean_value = 0

        df[column] = df[column].fillna(
            mean_value
        )

        print(
            f"{column}: {missing_before} "
            f"missing values replaced with mean "
            f"({mean_value:.4f})"
        )

    else:

        print(
            f"{column}: No missing values"
        )


# ==========================================================
# 5. CLEAN ARTIST NAMES
# ==========================================================

print("\nCleaning and Separating Multiple Artists")

artist_df = df.copy()

# Convert artist names to string while preserving missing values
artist_df["artists"] = (
    artist_df["artists"]
    .astype("string")
    .str.strip()
)

# Remove missing and invalid artist names BEFORE splitting
invalid_names = [
    "",
    "nan",
    "none",
    "null",
    "<na>",
    "n/a",
    "na",
    "unknown",
    "not available"
]

artist_df = artist_df[
    artist_df["artists"].notna()
    & ~artist_df["artists"].str.lower().isin(invalid_names)
].copy()

# Split multiple artists
artist_df["artists"] = artist_df["artists"].str.split(";")

# Separate individual artists
artist_df = artist_df.explode("artists")

# Clean individual artist names
artist_df["artists"] = (
    artist_df["artists"]
    .astype("string")
    .str.strip()
)

# Remove invalid names AFTER splitting
artist_df = artist_df[
    artist_df["artists"].notna()
    & ~artist_df["artists"].str.lower().isin(invalid_names)
].copy()

# Reset index
artist_df = artist_df.reset_index(drop=True)

# Final verification
print("\nARTIST CLEANING RESULTS")

print("Total Artist Records:", len(artist_df))
print("Missing Artists:", artist_df["artists"].isna().sum())
print(
    "Empty Artists:",
    (artist_df["artists"].str.len() == 0).sum()
)

print("\nExample Artists:")
print(artist_df[["artists", "track_genre"]].head(10))

assert artist_df["artists"].notna().all(), "Missing artist names detected!"
assert (artist_df["artists"].str.len() > 0).all(), "Empty artist names detected!"

# ==========================================================
# 6. CLEAN GENRE INFORMATION
# ==========================================================

artist_df['track_genre'] = (
    artist_df['track_genre']
    .fillna('')
    .astype(str)
    .str.strip()
)


# ==========================================================
# 7. CREATE ARTIST AUDIO PROFILES
# ==========================================================

print("\nCreating Artist Audio Profiles")

artist_profiles = (
    artist_df
    .groupby('artists', sort=True)[audio_columns]
    .mean()
    .reset_index()
)

print("\nArtist Profiles Shape:")
print(artist_profiles.shape)


# ==========================================================
# 8. CREATE ARTIST GENRE PROFILES
# ==========================================================

print("\nCreating Artist Genre Profiles")

artist_genres = (
    artist_df
    .groupby('artists', sort=True)['track_genre']
    .apply(
        lambda x: ' '.join(
            sorted(
                set(
                    genre.strip()
                    for genre in x
                    if genre.strip() != ''
                )
            )
        )
    )
    .reset_index()
)

print("\nArtist Genres Shape:")
print(artist_genres.shape)


# ==========================================================
# 9. MERGE AUDIO AND GENRE PROFILES
# ==========================================================

artist_data = pd.merge(
    artist_profiles,
    artist_genres,
    on='artists',
    how='inner',
    validate='one_to_one'
)


# ==========================================================
# 10. FINAL ARTIST DATA CLEANING
# ==========================================================

print("\nFinal Artist Data Cleaning")

invalid_names = [
    "",
    "nan",
    "none",
    "null",
    "<na>",
    "n/a",
    "na",
    "unknown",
    "not available"
]

# Clean artist names
artist_data["artists"] = (
    artist_data["artists"]
    .astype("string")
    .str.strip()
)

# Remove invalid artist names
artist_data = artist_data[
    artist_data["artists"].notna()
    & ~artist_data["artists"].str.lower().isin(invalid_names)
].copy()

# Remove duplicate artist profiles
artist_data = artist_data.drop_duplicates(
    subset=["artists"],
    keep="first"
)

# Sort artist records consistently
artist_data = artist_data.sort_values(
    by="artists",
    key=lambda x: x.str.lower()
).reset_index(drop=True)

# Verification
print("\nFINAL CLEANING RESULTS")

print("Null Artists:", artist_data["artists"].isna().sum())
print("Empty Artists:", (artist_data["artists"].str.strip() == "").sum())
print("Duplicate Artists:", artist_data["artists"].duplicated().sum())
print("Final Artist Count:", len(artist_data))

print("\nFinal Artist Dataset Shape:")
print(artist_data.shape)

# ==========================================================
# 11. VERIFY AUDIO DATA
# ==========================================================

if artist_data[audio_columns].isnull().any().any():

    raise ValueError(
        "Missing numerical values remain in artist profiles."
    )

if not np.isfinite(
    artist_data[audio_columns].to_numpy(dtype=float)
).all():

    raise ValueError(
        "Non-finite numerical values found in artist profiles."
    )


# ==========================================================
# 12. SAVE AND VERIFY ARTIST PROFILES
# ==========================================================

print("\nSaving Artist Profiles")

# Final cleaning immediately before saving
artist_data["artists"] = (
    artist_data["artists"]
    .astype("string")
    .str.strip()
)

invalid_names = ["", "nan", "none", "null", "<na>"]

artist_data = artist_data[
    artist_data["artists"].notna()
    & ~artist_data["artists"].str.lower().isin(invalid_names)
].copy()

artist_data = (
    artist_data
    .sort_values("artists", key=lambda x: x.str.lower())
    .reset_index(drop=True)
)

# Save
output_file = DATA_DIR / "artist_profiles.csv"

artist_data.to_csv(output_file, index=False)

# Read the actual saved file
saved_data = pd.read_csv(output_file)

print("\nSAVED CSV VERIFICATION")
print("File:", output_file.resolve())
print("Total profiles:", len(saved_data))
print("Missing names:", saved_data["artists"].isna().sum())
print(
    "Empty names:",
    (saved_data["artists"].fillna("").astype(str).str.strip() == "").sum()
)
print("Duplicate names:", saved_data["artists"].duplicated().sum())

if saved_data["artists"].isna().any() or (
    saved_data["artists"].fillna("").astype(str).str.strip() == ""
).any():
    raise ValueError("Invalid artist names remain in saved CSV!")


# ==========================================================
# 13. TF-IDF GENRE VECTORIZATION
# ==========================================================

print("\nGenerating TF-IDF Genre Features")

tfidf = TfidfVectorizer()

genre_matrix = tfidf.fit_transform(
    artist_data['track_genre']
)

print("\nGenre Matrix Shape:")
print(genre_matrix.shape)

print("\nNumber of Genre Features:")
print(
    len(
        tfidf.get_feature_names_out()
    )
)


# ==========================================================
# 14. SAVE TF-IDF MODEL
# ==========================================================

with open(
    MODEL_DIR / "tfidf_vectorizer.pkl",
    "wb"
) as f:

    pickle.dump(
        tfidf,
        f
    )

print("\nTF-IDF Model Saved.")


# ==========================================================
# 15. SAVE GENRE MATRIX
# ==========================================================

with open(
    MODEL_DIR / "genre_matrix.pkl",
    "wb"
) as f:

    pickle.dump(
        genre_matrix,
        f
    )

print("Genre Matrix Saved.")


# ==========================================================
# 16. MIN-MAX SCALING
# ==========================================================

print("\nApplying Min-Max Scaling")

audio_features = artist_data[
    audio_columns
]

scaler = MinMaxScaler()

scaled_audio = scaler.fit_transform(
    audio_features
)

print("\nScaled Audio Shape:")
print(scaled_audio.shape)


# ==========================================================
# 17. SAVE SCALER
# ==========================================================

with open(
    MODEL_DIR / "scaler.pkl",
    "wb"
) as f:

    pickle.dump(
        scaler,
        f
    )

print("Scaler Saved.")


# ==========================================================
# 18. SAVE SCALED AUDIO FEATURES
# ==========================================================

with open(
    MODEL_DIR / "scaled_audio.pkl",
    "wb"
) as f:

    pickle.dump(
        scaled_audio,
        f
    )

print("Scaled Audio Saved.")


# ==========================================================
# 19. CREATE FINAL HYBRID FEATURE MATRIX
# ==========================================================

print("\nCreating Final Feature Matrix")

final_features = hstack(
    [
        scaled_audio * 15,
        genre_matrix
    ]
).tocsr()

print("\nFinal Feature Matrix Shape:")
print(final_features.shape)


# ==========================================================
# 20. SAVE FINAL FEATURE MATRIX
# ==========================================================

with open(
    MODEL_DIR / "final_features.pkl",
    "wb"
) as f:

    pickle.dump(
        final_features,
        f
    )

print("Final Feature Matrix Saved.")


# ==========================================================
# 21. SAVE ARTIST NAMES
# ==========================================================

artist_data[
    ['artists']
].to_csv(
    DATA_DIR / "artist_names.csv",
    index=False
)

print("Artist Names Saved.")



# ==========================================================
# 22. FEATURE IMPORTANCE VISUALIZATION
# ==========================================================

print("\nGenerating Feature Importance Analysis")

# Use normalized audio features
normalized_audio = pd.DataFrame(
    scaled_audio,
    columns=audio_columns
)

# Calculate standard deviation after normalization
feature_std = normalized_audio.std()

# Calculate variance
feature_variance = normalized_audio.var()

# Normalize variance into percentages
feature_importance = (
    feature_variance / feature_variance.sum()
) * 100

# Create feature importance dataframe
feature_importance_df = pd.DataFrame({

    "feature": audio_columns,

    "standard_deviation": feature_std.values,

    "variance": feature_variance.values,

    "importance_percentage": feature_importance.values

})

# Sort by importance
feature_importance_df = (
    feature_importance_df
    .sort_values(
        by="importance_percentage",
        ascending=False
    )
)

# Save results
feature_importance_df.to_csv(
    DATA_DIR / "feature_importance.csv",
    index=False
)

print("\nFEATURE VARIABILITY ANALYSIS")

print(feature_importance_df)

print("\nFeature analysis saved successfully.")


# ==========================================================
# 23. FINAL MODEL DIMENSION VERIFICATION
# ==========================================================

print("\n" + "=" * 60)

print("FINAL MODEL DIMENSION VERIFICATION")

print("=" * 60)

print(
    "Artist Profiles:",
    artist_data.shape
)

print(
    "Genre Matrix:",
    genre_matrix.shape
)

print(
    "Scaled Audio:",
    scaled_audio.shape
)

print(
    "Final Feature Matrix:",
    final_features.shape
)


# Verify row alignment

assert (
    len(artist_data)
    == genre_matrix.shape[0]
), "Artist and genre matrix dimensions do not match!"

assert (
    len(artist_data)
    == scaled_audio.shape[0]
), "Artist and audio matrix dimensions do not match!"

assert (
    len(artist_data)
    == final_features.shape[0]
), "Artist and final feature matrix dimensions do not match!"


# Verify feature dimensions

assert (
    genre_matrix.shape[1]
    == len(tfidf.get_feature_names_out())
)

assert (
    scaled_audio.shape[1]
    == len(audio_columns)
)


print("\nALL MODEL DIMENSIONS MATCH!")

print("\nFeature Engineering Completed Successfully.")

print("=" * 60)