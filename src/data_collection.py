import pandas as pd

df = pd.read_csv("data/spotify_tracks.csv")

print("Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Rows (Head):")
print(df.head())

print("\nLast 5 Rows (Tail):")
print(df.tail())