import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "spotify_clean.csv"

TRAIN_FILE = DATA_DIR / "train_tracks.csv"
TEST_FILE = DATA_DIR / "test_tracks.csv"

# ==========================================
# LOAD CLEAN PREPROCESSED DATASET
# ==========================================

print("\n==========================================")
print("       DATASET SPLITTING")
print("==========================================")

df = pd.read_csv(INPUT_FILE)

print("\nOriginal Dataset Information")
print("Total Records:", len(df))

# ==========================================
# REMOVE DUPLICATES
# ==========================================

original_count = len(df)

# Remove duplicate tracks using track_id if available.
# Otherwise, remove completely identical rows.

if "track_id" in df.columns:
    df = df.drop_duplicates(subset=["track_id"], keep="first")
else:
    df = df.drop_duplicates(keep="first")

duplicates_removed = original_count - len(df)

print("\nDuplicate Removal")
print("Duplicates Removed:", duplicates_removed)
print("Unique Records:", len(df))

# ==========================================
# REMOVE MISSING VALUES
# ==========================================

required_columns = ["track_genre", "artists"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Required column '{column}' not found!")

df["track_genre"] = df["track_genre"].astype("string").str.strip()
df["artists"] = df["artists"].astype("string").str.strip()

df = df.dropna(subset=required_columns)

df = df[
    (df["track_genre"] != "")
    & (df["artists"] != "")
].copy()

print("\nAfter Removing Missing Values")
print("Total Records:", len(df))

# ==========================================
# 80:20 TRAIN TEST SPLIT
# ==========================================

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["track_genre"]
)

# ==========================================
# SAVE DATASETS
# ==========================================

train_df.to_csv(TRAIN_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n==========================================")
print("          SPLITTING COMPLETED")
print("==========================================")

print("Total Unique Records:", len(df))

print("\nTraining Dataset")
print("Records:", len(train_df))
print("Percentage:", round(len(train_df) / len(df) * 100, 2), "%")

print("\nTesting Dataset")
print("Records:", len(test_df))
print("Percentage:", round(len(test_df) / len(df) * 100, 2), "%")

print("\nDuplicate Verification")
print("Training duplicates:", train_df.duplicated().sum())
print("Testing duplicates:", test_df.duplicated().sum())

if "track_id" in df.columns:
    overlap = set(train_df["track_id"]) & set(test_df["track_id"])
    print("Track ID overlap between datasets:", len(overlap))

print("\nFiles Saved Successfully:")
print(TRAIN_FILE)
print(TEST_FILE)

print("\n==========================================")