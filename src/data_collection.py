import pandas as pd

df = pd.read_csv("data/spotify_tracks.csv")

print("Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())