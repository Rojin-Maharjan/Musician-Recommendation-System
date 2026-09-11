import pandas as pd

df = pd.read_csv("data/spotify_tracks.csv")

# Load Dataset
print("Original Shape:")
print(df.shape)

# Remove Unnecessary Columns
columns_to_drop = [
    'Unnamed: 0.1',
    'Unnamed: 0'
]

df.drop(columns=columns_to_drop, inplace=True)

print("\nShape after removing useless columns:")
print(df.shape)

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove rows with missing artist names
df.dropna(subset=['artists'], inplace=True)

# Check for Duplicates
duplicates = df.duplicated().sum()

print("\nDuplicate Rows:")
print(duplicates)

# Remove Duplicates
df.drop_duplicates(inplace=True)

print("\nShape after duplicate removal:")
print(df.shape)

# Standardize Text
df['artists'] = df['artists'].str.lower().str.strip()
# df['artists'] = df['artists'].str.lower()
# df['track_genre'] = df['track_genre'].str.lower()

df['artists'] = df['artists'].str.strip()
df['track_genre'] = df['track_genre'].str.strip()

print(df.head())
print(df.shape)

# Save Cleaned Dataset
df.to_csv(
    "data/processed/spotify_clean.csv",
    index=False
)

print("Clean dataset saved successfully")

print(df.shape)
