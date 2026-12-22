import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

all_results = []
# Load artist data
artist_data = pd.read_csv(
    "data/processed/artist_profiles.csv"
)

# Load feature matrix
with open(
    "models/final_features.pkl",
    "rb"
) as f:
    final_features = pickle.load(f)

print("Data Loaded Successfully")

def recommend_artists(
    artist_name,
    top_n=5
):

    artist_name = artist_name.lower()

    matches = artist_data[
        artist_data['artists'].str.lower()
        == artist_name
    ]

    if matches.empty:
        print(
            f"Artist '{artist_name}' not found."
        )
        return

    artist_index = matches.index[0]

    similarity_scores = cosine_similarity(
        final_features[artist_index],
        final_features
    ).flatten()

    similar_indices = (
        similarity_scores.argsort()[::-1]
    )

    recommendations = []
    
    
    for idx in similar_indices:

        if idx != artist_index:

            recommendations.append(
                {
                    "artist": artist_data.iloc[idx]['artists'],
                    "similarity": similarity_scores[idx] * 100
                }
            )

        if len(recommendations) == top_n:
            break

    print(
        f"\nTop {top_n} recommendations for "
        f"{artist_name}:"
    )

    for i, rec in enumerate(
    recommendations,
    start=1
    ):
        print(
            f"{i}. {rec['artist']} "
            f"(Score: {rec['similarity']:.2f}%)"
        )

# Test
test_artists = [
    "ed sheeran",
    "taylor swift",
    "drake",
    "imagine dragons",
    "the weeknd"
]

for artist in test_artists:

    print("\n" + "=" * 60)

    recommend_artists(
        artist,
        top_n=5
    )