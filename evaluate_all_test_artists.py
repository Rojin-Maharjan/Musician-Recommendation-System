import os
import pickle
import warnings

import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

TRAIN_FILE = os.path.join(DATA_DIR, "train_tracks.csv")
TEST_FILE = os.path.join(DATA_DIR, "test_tracks.csv")

VECTORIZER_FILE = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
SCALER_FILE = os.path.join(MODEL_DIR, "scaler.pkl")

OUTPUT_DIR = os.path.join(DATA_DIR, "evaluation_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo",
]

# Keep this consistent with the weight used to create your
# recommendation feature matrix.
AUDIO_WEIGHT = 1.0

TOP_K_VALUES = [5, 10, 20, 50]

# Chunking processes every test artist. It does not sample
# or exclude any test artists.
CHUNK_SIZE = 256

# ============================================================
# 2. LOAD DATA AND TRAINED TRANSFORMERS
# ============================================================

print("\nLoading dataset and trained transformers...")

train_tracks = pd.read_csv(TRAIN_FILE)
test_tracks = pd.read_csv(TEST_FILE)

with open(VECTORIZER_FILE, "rb") as file:
    tfidf = pickle.load(file)

with open(SCALER_FILE, "rb") as file:
    scaler = pickle.load(file)

required_columns = AUDIO_FEATURES + ["track_genre"]

for column in required_columns:
    if column not in train_tracks.columns:
        raise ValueError(f"Missing column in train_tracks.csv: {column}")

    if column not in test_tracks.columns:
        raise ValueError(f"Missing column in test_tracks.csv: {column}")


# ============================================================
# 3. IDENTIFY ARTIST COLUMN
# ============================================================

def find_artist_column(data):
    possible_names = [
        "artists",
        "artist",
        "artist_name",
        "artist_names",
    ]

    for name in possible_names:
        if name in data.columns:
            return name

    raise ValueError(
        "Could not find artist column. "
        "Expected one of: artists, artist, artist_name, artist_names."
    )


ARTIST_COLUMN = find_artist_column(train_tracks)

if ARTIST_COLUMN not in test_tracks.columns:
    raise ValueError(
        f"Artist column '{ARTIST_COLUMN}' is missing from test_tracks.csv."
    )


# ============================================================
# 4. CLEAN AND EXPLODE ARTIST NAMES
# ============================================================

def prepare_track_data(data):
    data = data.copy()

    data[ARTIST_COLUMN] = data[ARTIST_COLUMN].fillna("").astype(str)

    # Dataset artist names are separated by semicolons.
    data[ARTIST_COLUMN] = data[ARTIST_COLUMN].str.split(";")
    data = data.explode(ARTIST_COLUMN)

    data[ARTIST_COLUMN] = data[ARTIST_COLUMN].astype(str).str.strip()

    invalid_names = [
        "",
        "nan",
        "none",
        "n/a",
        "unknown",
    ]

    data = data[
        ~data[ARTIST_COLUMN].str.lower().isin(invalid_names)
    ].copy()

    for column in AUDIO_FEATURES:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data["track_genre"] = (
        data["track_genre"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    data = data.dropna(subset=AUDIO_FEATURES)

    data = data[
        data["track_genre"].ne("")
    ].copy()

    return data


train_tracks = prepare_track_data(train_tracks)
test_tracks = prepare_track_data(test_tracks)

print("Training track rows:", len(train_tracks))
print("Testing track rows:", len(test_tracks))


# ============================================================
# 5. CREATE ARTIST PROFILES
# ============================================================

def create_artist_profiles(data):
    audio_profiles = (
        data.groupby(ARTIST_COLUMN)[AUDIO_FEATURES]
        .mean()
    )

    genre_profiles = (
        data.groupby(ARTIST_COLUMN)["track_genre"]
        .apply(
            lambda genres: sorted(
                set(
                    genre.strip()
                    for genre in genres
                    if genre.strip()
                )
            )
        )
    )

    profiles = audio_profiles.join(
        genre_profiles.rename("genres")
    )

    profiles = profiles.reset_index()

    profiles = profiles.rename(
        columns={ARTIST_COLUMN: "artist"}
    )

    profiles["genre_text"] = profiles["genres"].apply(
        lambda genres: " ".join(genres)
    )

    return profiles


print("\nCreating artist profiles...")

train_artists = create_artist_profiles(train_tracks)
test_artists = create_artist_profiles(test_tracks)

print("Training catalogue artists:", len(train_artists))
print("Test artists:", len(test_artists))

if train_artists.empty or test_artists.empty:
    raise ValueError("Training or testing artist profiles are empty.")


# ============================================================
# 6. TRANSFORM ARTIST FEATURES
# ============================================================

print("\nTransforming audio and genre features...")

train_audio = scaler.transform(
    train_artists[AUDIO_FEATURES]
)

test_audio = scaler.transform(
    test_artists[AUDIO_FEATURES]
)

train_genres = tfidf.transform(
    train_artists["genre_text"]
)

test_genres = tfidf.transform(
    test_artists["genre_text"]
)

train_features = hstack(
    [
        csr_matrix(train_audio * AUDIO_WEIGHT),
        train_genres,
    ],
    format="csr"
)

test_features = hstack(
    [
        csr_matrix(test_audio * AUDIO_WEIGHT),
        test_genres,
    ],
    format="csr"
)

print("Training feature matrix:", train_features.shape)
print("Testing feature matrix:", test_features.shape)

if train_features.shape[1] != test_features.shape[1]:
    raise ValueError("Training and testing feature dimensions do not match.")


# ============================================================
# 7. GENRE-OVERLAP RELEVANCE
# ============================================================

# A recommendation is relevant when the recommended artist
# shares at least one genre with the test artist.

catalogue_genres = train_artists["genres"].tolist()
catalogue_names = train_artists["artist"].astype(str).tolist()

test_genre_sets = test_artists["genres"].tolist()
test_names = test_artists["artist"].astype(str).tolist()

catalogue_genre_sets = [
    set(genres) for genres in catalogue_genres
]

test_genre_sets = [
    set(genres) for genres in test_genre_sets
]


# ============================================================
# 8. METRIC FUNCTIONS
# ============================================================

def calculate_metrics(recommendation_indices, relevant_flags, total_relevant, k):

    flags = np.asarray(relevant_flags[:k], dtype=int)

    actual_k = len(flags)

    if actual_k == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "map": 0.0,
            "ndcg": 0.0,
            "hit_rate": 0.0,
        }

    relevant_count = int(flags.sum())

    precision = relevant_count / actual_k

    recall = (
        relevant_count / total_relevant
        if total_relevant > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    # Average Precision at K
    cumulative_relevant = np.cumsum(flags)
    precision_at_each_rank = (
        cumulative_relevant / np.arange(1, actual_k + 1)
    )

    denominator = min(total_relevant, actual_k)

    average_precision = (
        np.sum(precision_at_each_rank * flags) / denominator
        if denominator > 0
        else 0.0
    )

    # Binary NDCG at K
    discounts = np.log2(
        np.arange(2, actual_k + 2)
    )

    dcg = np.sum(flags / discounts)

    ideal_relevant = min(total_relevant, actual_k)

    ideal_flags = np.ones(ideal_relevant)

    ideal_discounts = np.log2(
        np.arange(2, ideal_relevant + 2)
    )

    idcg = (
        np.sum(ideal_flags / ideal_discounts)
        if ideal_relevant > 0
        else 0.0
    )

    ndcg = dcg / idcg if idcg > 0 else 0.0

    hit_rate = 1.0 if relevant_count > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map": average_precision,
        "ndcg": ndcg,
        "hit_rate": hit_rate,
    }


# ============================================================
# 9. EVALUATE EVERY TEST ARTIST
# ============================================================

print("\nStarting recommendation evaluation...")
print("All test artists will be evaluated.")

max_k = max(TOP_K_VALUES)

recommendation_rows = []
individual_rows = []

total_test_artists = len(test_artists)

for start in range(0, total_test_artists, CHUNK_SIZE):

    end = min(start + CHUNK_SIZE, total_test_artists)

    print(
        f"Evaluating test artists {start + 1} "
        f"to {end} of {total_test_artists}..."
    )

    test_feature_chunk = test_features[start:end]

    similarity_matrix = cosine_similarity(
        test_feature_chunk,
        train_features,
        dense_output=True
    )

    for local_index in range(end - start):

        test_index = start + local_index

        test_artist = test_names[test_index]
        test_genres = test_genre_sets[test_index]

        similarities = similarity_matrix[local_index].copy()

        # Do not recommend the same artist to itself.
        similarities[
            np.array(catalogue_names) == test_artist
        ] = -1

        # Get the highest-scoring catalogue artists.
        candidate_count = min(max_k, len(catalogue_names))

        top_indices = np.argpartition(
            similarities,
            -candidate_count
        )[-candidate_count:]

        top_indices = top_indices[
            np.argsort(similarities[top_indices])[::-1]
        ]

        relevant_flags = []

        # Count all relevant catalogue artists, excluding
        # the test artist itself.
        total_relevant = 0

        for catalogue_index, candidate_genres in enumerate(
            catalogue_genre_sets
        ):
            if catalogue_names[catalogue_index] == test_artist:
                continue

            if test_genres.intersection(candidate_genres):
                total_relevant += 1

        # Determine relevance of each ranked recommendation.
        for rank, catalogue_index in enumerate(top_indices, start=1):

            recommended_artist = catalogue_names[catalogue_index]

            recommended_genres = catalogue_genre_sets[
                catalogue_index
            ]

            genre_overlap = len(
                test_genres.intersection(recommended_genres)
            )

            relevant = 1 if genre_overlap > 0 else 0

            relevant_flags.append(relevant)

            similarity_score = float(
                similarities[catalogue_index]
            )

            recommendation_rows.append({
                "test_artist": test_artist,
                "recommended_artist": recommended_artist,
                "rank": rank,
                "similarity_score": similarity_score,
                "similarity_percentage": similarity_score * 100,
                "genre_overlap": genre_overlap,
                "relevant": relevant,
            })

        # Calculate metrics at each requested K.
        artist_metrics = {
            "test_artist": test_artist,
            "test_genres": " | ".join(sorted(test_genres)),
            "total_relevant_in_catalogue": total_relevant,
            "recommendations_generated": len(top_indices),
        }

        for k in TOP_K_VALUES:

            metrics = calculate_metrics(
                top_indices,
                relevant_flags,
                total_relevant,
                k
            )

            for metric_name, metric_value in metrics.items():
                artist_metrics[
                    f"{metric_name}@{k}"
                ] = metric_value

        individual_rows.append(artist_metrics)

    del similarity_matrix


# ============================================================
# 10. SAVE INDIVIDUAL ARTIST RESULTS
# ============================================================

print("\nSaving individual artist evaluation...")

individual_df = pd.DataFrame(individual_rows)

individual_file = os.path.join(
    OUTPUT_DIR,
    "individual_artist_evaluation_all_k.csv"
)

individual_df.to_csv(
    individual_file,
    index=False
)


# ============================================================
# 11. SAVE ALL RECOMMENDATIONS
# ============================================================

print("Saving recommendation results...")

recommendations_df = pd.DataFrame(recommendation_rows)

recommendations_file = os.path.join(
    OUTPUT_DIR,
    "all_test_artist_recommendations_top50.csv"
)

recommendations_df.to_csv(
    recommendations_file,
    index=False
)


# ============================================================
# 12. CALCULATE OVERALL METRICS
# ============================================================

print("\nCalculating overall evaluation metrics...")

summary_rows = []

for k in TOP_K_VALUES:

    metric_row = {"K": k}

    metric_columns = [
        f"precision@{k}",
        f"recall@{k}",
        f"f1@{k}",
        f"map@{k}",
        f"ndcg@{k}",
        f"hit_rate@{k}",
    ]

    metric_labels = [
        "Average Precision",
        "Average Recall",
        "Average F1",
        "MAP",
        "Average NDCG",
        "Hit Rate",
    ]

    for column, label in zip(metric_columns, metric_labels):

        metric_row[label] = (
            individual_df[column].mean() * 100
        )

    summary_rows.append(metric_row)


summary_df = pd.DataFrame(summary_rows)

summary_file = os.path.join(
    OUTPUT_DIR,
    "final_recommendation_evaluation_all_k.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)


# ============================================================
# 13. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("FINAL ARTIST RECOMMENDATION EVALUATION")
print("=" * 65)

print("Total test artists:", total_test_artists)
print("Successfully evaluated:", len(individual_df))
print("Training catalogue artists:", len(train_artists))
print("Total recommendations generated:", len(recommendations_df))

print("\nOVERALL METRICS (%)")
print("-" * 65)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}"
    )
)

print("\nOUTPUT FILES")
print("-" * 65)
print(individual_file)
print(recommendations_file)
print(summary_file)

print("\nEvaluation completed successfully.")