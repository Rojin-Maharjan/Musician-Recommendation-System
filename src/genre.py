import pandas as pd

# Load dataset
df = pd.read_csv("data/processed/spotify_clean.csv")

# Count songs per genre
genre_counts = df['track_genre'].value_counts()

print("\nNumber of Songs in Each Genre:")
print(genre_counts)


genre_counts = df['track_genre'].value_counts().reset_index()

genre_counts.columns = [
    'Genre',
    'Number_of_Songs'
]

genre_counts.to_csv(
    "data/processed/genre_song_count.csv",
    index=False
)

print("Genre count saved successfully.")