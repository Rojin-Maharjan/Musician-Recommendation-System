import streamlit as st
import pandas as pd
import numpy as np
import pickle
import html

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================================
# 1. PAGE CONFIGURATION``
# ==========================================================

st.set_page_config(
    page_title="MUSIFY | Music Discovery",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed" 
MODEL_DIR = BASE_DIR / "models"

AUDIO_COLUMNS = [
    "danceability",
    "energy",
    "loudness",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo"
]


# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Caveat:wght@500;600;700&family=Inter:wght@400;500;600;700;800&family=Oswald:wght@600;700&display=swap');
:root {{ --ink:#171717; --paper:#fbfaf6; --line:#dfe5e7; --yellow:#f5cf46; --pink:#ed5a94; --green:#35b88a; --blue:#3168d9; }}
html, body, [class*="css"] {{ font-family:Inter,Arial,sans-serif; }}
.stApp, [data-testid="stAppViewContainer"] {{ color:var(--ink); background-color:var(--paper); background-image:linear-gradient(90deg,transparent 0 7%,#ee9b9b88 7.1%,transparent 7.25%),repeating-linear-gradient(180deg,transparent 0 27px,var(--line) 28px,transparent 29px); background-attachment:fixed; }}
[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stSidebar"] {{ display:none; }}
footer {{ visibility:hidden; }}
.block-container {{ max-width:1080px; background:transparent; padding-top:8px; padding-bottom:28px; }}
.brand {{ font-size:15px; font-weight:900; line-height:1; letter-spacing:-.7px; color:#111; }}
.brand-subtitle {{ font-size:8px; letter-spacing:1px; color:#555; margin-top:3px; font-weight:800; }}
hr {{ border-color:#cfd5d7; margin:8px 0 22px; }}
.hero-label {{ color:#262626; font-family:Caveat,cursive; font-size:19px; font-weight:700; text-align:center; margin:32px 0 2px; }}
.hero-label:before {{ content:"MADE FOR MUSIC"; display:inline-block; position:absolute; left:25%; transform:translateY(2px); background:#a8ddc7; border-radius:14px; padding:3px 12px; font:700 8px Inter,sans-serif; letter-spacing:1px; box-shadow:0 2px 4px #0002; }}
.hero-label:after {{ content:"SWEAT THE DETAILS"; display:inline-block; position:absolute; right:25%; transform:translateY(2px); background:#f5df8b; border-radius:14px; padding:3px 12px; font:700 8px Inter,sans-serif; letter-spacing:1px; box-shadow:0 2px 4px #0002; }}
.hero-title {{ font-family:Oswald,Impact,sans-serif; font-size:clamp(54px,8vw,88px); line-height:1.05; font-weight:700; letter-spacing:2px; text-align:center; color:#111; border:2px solid #f07b58; border-radius:3px; width:max-content; max-width:100%; margin:10px auto 12px; padding:0 24px; transform:rotate(-1deg); }}
.hero-title span {{ color:#111; }}
.hero-description {{ color:#242424; font-family:Caveat,cursive; font-size:23px; font-weight:600; line-height:1.25; text-align:center; max-width:640px; margin:0 auto 25px; }}
.section-label {{ color:#222; font-family:Caveat,cursive; font-size:19px; font-weight:700; margin:18px 0 0; }}
.section-title {{ display:table; font-family:Caveat,cursive; font-size:29px; font-weight:700; color:#111; border:1.5px solid #333; border-radius:3px; padding:0 12px; margin:4px auto 6px; }}
.section-description {{ color:#333; font-family:Caveat,cursive; text-align:center; font-size:18px; margin-bottom:17px; }}
.stApp input, .stApp textarea {{ background:#fffdf8!important; color:#050301!important; border-color:#b8b2a4!important; border-radius:4px!important; box-shadow:none!important; }}
.stApp input::placeholder, .stApp textarea::placeholder {{ color:#000!important; opacity:1!important; }}
.stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div {{ background:#fffdf8!important; color:#171717!important; border:1px solid #b8b2a4!important; border-radius:5px!important; box-shadow:none!important; outline:none!important; }}
.st-key-genre_selection [data-baseweb="select"] > div {{ border:1px solid #b8b2a4!important; box-shadow:none!important; outline:none!important; }}
.st-key-genre_selection [data-baseweb="select"] > div:focus-within {{ border:1px solid #b8b2a4!important; box-shadow:none!important; outline:none!important; }}
.stMultiSelect [data-baseweb="select"] input {{ background:transparent!important; color:#171717!important; box-shadow:none!important; }}
.stMultiSelect [data-baseweb="select"] > div:focus-within {{ border-color:#b8b2a4!important; box-shadow:none!important; outline:none!important; }}
.stMultiSelect [data-baseweb="select"] > div > div {{ background:transparent!important; }}
.stApp label, .stApp [data-testid="stWidgetLabel"] p {{ color:#171717!important; font-size:12px; font-weight:700; }}
.stMultiSelect [data-baseweb="tag"] {{ background:#f5cf46!important; color:#171717!important; border-radius:3px!important; }}
div[data-testid="stExpander"] {{ background:#fffdf7cc; border:1px solid #bbb; border-radius:4px; box-shadow:3px 4px 0 #0000000d; }}
div[data-testid="stExpander"] summary {{ color:#171717; font-size:12px; font-weight:700; }}
div.stButton > button, [data-testid="stDownloadButton"] button {{ background:#171717; color:#fff; border:0; border-radius:2px; min-height:42px; font-size:11px; font-weight:800; letter-spacing:.7px; box-shadow:4px 4px 0 #f5cf46; }}
div.stButton > button:hover, [data-testid="stDownloadButton"] button:hover {{ background:#333; color:#fff; border:0; transform:translate(-1px,-1px); }}
.st-key-discover_music {{ display:flex; justify-content:center; margin:4px auto 8px; position:relative; }}
.st-key-discover_music:before {{ content:""; position:absolute; width:calc(100% - 6px); height:calc(100% - 5px); left:calc(50% + 1px); top:3px; transform:translateX(-50%) rotate(-.7deg); border:1.3px solid #333; border-radius:4px 2px 5px 3px / 2px 4px 3px 5px; pointer-events:none; }}
.st-key-discover_music button {{ background:#fffdf8; color:#111; border:1.5px solid #333; border-radius:2px 4px 3px 2px / 4px 2px 5px 3px; box-shadow:none; font-family:Caveat,cursive!important; font-size:29px!important; font-weight:700!important; letter-spacing:0; min-height:48px; padding:0 12px; transform:rotate(.35deg); }}
.st-key-discover_music button * {{ font-family:Caveat,cursive!important; font-size:29px!important; font-weight:700!important; }}
.st-key-discover_music button:hover {{ background:#fffdf8; color:#111; border-color:#333; box-shadow:3px 3px 0 #f5cf46; transform:rotate(.35deg) translate(-1px,-1px); }}
.artist-card {{ background:#fffdf2e8; border:1.5px solid #333; border-radius:3px; padding:11px; margin-bottom:7px; min-height:132px; box-shadow:4px 5px 0 #00000012; display:flex; align-items:center; gap:12px; position:relative; transform:rotate(-.35deg); }}
.cover-art {{ width:108px; height:108px; flex:0 0 108px; border:2px solid #ef7757; border-radius:50%; background:radial-gradient(circle at center,#f2e6c3 0 15%,#aaa 16% 19%,#191919 20% 100%); display:grid; place-items:center; color:white; font-family:Oswald,sans-serif; font-size:30px; font-weight:800; letter-spacing:-1px; text-shadow:0 1px 5px #000; }}
.artist-details {{ min-width:0; padding-right:20px; }}
.artist-rank {{ color:#171717; font-size:9px; font-weight:800; letter-spacing:1px; background:#a8ddc7; border-radius:10px; padding:3px 8px; display:table; }}
.artist-name {{ color:#111; font-size:16px; font-weight:800; margin-top:5px; margin-bottom:4px; }}
.artist-genres {{ color:#555; font-family:Caveat,cursive; font-size:16px; line-height:1.3; }}
.match-score {{ color:#111; font-size:14px; font-weight:800; margin-top:6px; }}
.artist-card:after {{ content:"↗"; position:absolute; right:9px; top:9px; border:1px solid #444; background:#f5cf46; padding:2px 6px; font-size:11px; color:#111; }}
.stApp a {{ color:#152c88; font-size:10px; font-weight:700; }}
.footer {{ text-align:center; padding:22px 10px 8px; }}
.footer-brand {{ color:#111; font-family:Oswald,sans-serif; font-size:20px; font-weight:900; letter-spacing:3px; }}
.footer-subtitle {{ color:#555; font-size:8px; letter-spacing:2px; margin-top:5px; }}
.footer-description {{ color:#555; font-family:Caveat,cursive; font-size:15px; margin-top:8px; }}
@media(max-width:700px) {{ .block-container {{ padding:10px; }} .hero-title {{ font-size:50px; padding:0 12px; }} .hero-label:before {{ left:4%; }} .hero-label:after {{ right:4%; }} .artist-card {{ min-height:112px; padding:8px; gap:9px; }} .cover-art {{ height:88px; width:88px; flex-basis:88px; }} .artist-name {{font-size:14px;}} }}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 5. LOAD DATA AND MODELS
# ==========================================================

@st.cache_resource
def load_system():

    artist_data = pd.read_csv(
        DATA_DIR / "artist_profiles.csv"
    )

    spotify_data = pd.read_csv(
        DATA_DIR / "spotify_clean.csv"
    )

    with open(
        MODEL_DIR / "genre_matrix.pkl",
        "rb"
    ) as f:

        genre_matrix = pickle.load(f)

    with open(
        MODEL_DIR / "scaled_audio.pkl",
        "rb"
    ) as f:

        scaled_audio = pickle.load(f)

    with open(
        MODEL_DIR / "tfidf_vectorizer.pkl",
        "rb"
    ) as f:

        tfidf = pickle.load(f)

    with open(
        MODEL_DIR / "scaler.pkl",
        "rb"
    ) as f:

        scaler = pickle.load(f)

    # Verify dimensions without modifying row order

    if not (
        len(artist_data)
        == genre_matrix.shape[0]
        == scaled_audio.shape[0]
    ):

        raise ValueError(
            "Dataset and model dimensions do not match. "
            "Run feature_engineering.py again."
        )

    if genre_matrix.shape[1] != len(
        tfidf.get_feature_names_out()
    ):

        raise ValueError(
            "Genre matrix and TF-IDF vectorizer do not match."
        )

    if scaled_audio.shape[1] != len(AUDIO_COLUMNS):

        raise ValueError(
            "Audio feature dimensions do not match."
        )

    return (
        artist_data,
        spotify_data,
        genre_matrix,
        scaled_audio,
        tfidf,
        scaler
    )


try:

    (
        artist_data,
        spotify_data,
        genre_matrix,
        scaled_audio,
        tfidf,
        scaler
    ) = load_system()

except Exception as error:

    st.error(
        f"Unable to load recommendation system: {error}"
    )

    st.stop()


# ==========================================================
# 6. PREPARE DATA
# ==========================================================

# Preserve artist profile order.
# Do not drop, sort or reset artist_data.

artist_names = (
    artist_data["artists"]
    .fillna("")
    .astype(str)
    .str.strip()
)

artist_lookup = {}

for name in artist_names:

    if name and name.lower() != "nan":

        artist_lookup.setdefault(
            name.casefold(),
            name
        )


available_artists = sorted(
    artist_lookup.values(),
    key=str.casefold
)


# Available genres directly from dataset

available_genres = sorted(
    spotify_data["track_genre"]
    .dropna()
    .astype(str)
    .str.strip()
    .loc[lambda x: x != ""]
    .unique()
)


# Separate multiple artists in tracks

track_data = spotify_data.copy()

track_data["artists"] = (
    track_data["artists"]
    .fillna("")
    .astype(str)
    .str.split(";")
)

track_data = track_data.explode(
    "artists"
)

track_data["artists"] = (
    track_data["artists"]
    .astype(str)
    .str.strip()
)

track_data = track_data[
    (track_data["artists"] != "")
    &
    (track_data["artists"].str.lower() != "nan")
].reset_index(drop=True)


# ==========================================================
# 7. HELPER FUNCTIONS
# ==========================================================

def get_artist_profile(artist):

    matches = artist_data[
        artist_names.str.casefold()
        == artist.casefold()
    ]

    if matches.empty:
        return None

    return matches.iloc[0]


def get_audio_vector(row):

    values = []

    for column in AUDIO_COLUMNS:

        value = pd.to_numeric(
            row.get(column, np.nan),
            errors="coerce"
        )

        if pd.isna(value):

            index = AUDIO_COLUMNS.index(column)

            value = scaler.data_min_[index] + (
                scaler.data_range_[index] / 2
            )

        values.append(float(value))

    return np.array(values, dtype=float)


def calculate_audio_similarity(
    user_audio,
    artist_audio
):

    differences = artist_audio - user_audio

    distances = np.sqrt(
        np.mean(
            differences ** 2,
            axis=1
        )
    )

    similarity = (1 - distances) * 100

    return np.clip(similarity, 0, 100)


# ==========================================================
# 8. HEADER AND THEME SWITCH
# ==========================================================

header_left, header_nav = st.columns([1, 4], vertical_alignment="center")

with header_left:

    st.html("""
    <div style="padding-top:5px;">
        <div class="brand">MUSIFY</div>
        <div class="brand-subtitle">
            MUSIC DISCOVERY
        </div>
    </div>
    """)


with header_nav:

    st.html('<div style="text-align:center;font-size:9px;font-weight:700">DISCOVER　 ·　 GENRES　 ·　 ABOUT</div>')


st.markdown("<hr>", unsafe_allow_html=True)


# ==========================================================
# 9. HERO SECTION
# ==========================================================

st.html("""
<div class="hero-label">
    PERSONALIZED MUSIC DISCOVERY
</div>

<div class="hero-title">
    FIND YOUR<br>
    NEXT <span>FAVOURITE.</span>
</div>

<div class="hero-description">
    Tell us what you listen to.
    Discover artists and music that match your taste.
</div>
""")


st.divider()


# ==========================================================
# 10. USER PREFERENCES
# ==========================================================

st.html("""
<div class="section-label">
    YOUR MUSIC TASTE
</div>
""")

generate = st.button(
    "Find music that matches my taste",
    key="discover_music",
    width="content"
)

st.html("""
<div class="section-description">
    Choose an artist and your favourite genres.
</div>
""")


col1, col2 = st.columns(
    2,
    gap="large"
)


# ----------------------------------------------------------
# FAVOURITE ARTIST
# ----------------------------------------------------------

with col1:

    st.markdown("**Favourite Artist**")

    artist_input = st.text_input(
        "Enter your favourite artist",
        placeholder="e.g. Ed Sheeran",
        label_visibility="collapsed",
        key="artist_input"
    )

    selected_artists = []

    if artist_input.strip():

        matched_artist = artist_lookup.get(
            artist_input.strip().casefold()
        )

        if matched_artist:

            selected_artists = [matched_artist]

            st.caption(
                f"✓ Selected: {matched_artist}"
            )

        else:

            st.warning(
                "Artist not found in our dataset."
            )


# ----------------------------------------------------------
# GENRE SELECTION
# ----------------------------------------------------------

with col2:

    st.markdown("**Favourite Genres**")

    selected_genres = st.multiselect(
        "Choose your favourite genres",
        options=available_genres,
        placeholder="Search music genres...",
        label_visibility="collapsed",
        key="genre_selection"
    )


# ==========================================================
# 11. SPECIFIC SONG PREFERENCES
# ==========================================================

selected_songs = []

if selected_artists:

    with st.expander(
        "REFINE WITH A SPECIFIC SONG (OPTIONAL)",
        expanded=False
    ):

        artist = selected_artists[0]

        artist_tracks = track_data[
            track_data["artists"].str.casefold()
            == artist.casefold()
        ]

        song_options = sorted(
            artist_tracks["track_name"]
            .dropna()
            .astype(str)
            .unique(),
            key=str.casefold
        )

        if song_options:

            selected_song = st.selectbox(
                "Choose a song",
                options=["No specific song"] + song_options
            )

            if selected_song != "No specific song":

                selected_songs.append(
                    (artist, selected_song)
                )

        else:

            st.caption(
                "No songs found for this artist."
            )


# ==========================================================
# 12. AUDIO PREFERENCES
# ==========================================================

with st.expander(
    "CUSTOMIZE YOUR SOUND (OPTIONAL)",
    expanded=False
):

    st.caption(
        "Adjust the musical characteristics you prefer."
    )

    use_audio = st.checkbox(
        "Enable custom audio preferences",
        value=False
    )

    audio_preferences = {}

    if use_audio:

        col1, col2 = st.columns(2)

        with col1:

            audio_preferences["danceability"] = st.slider(
                "Danceability",
                0.0, 1.0, 0.5
            )

            audio_preferences["energy"] = st.slider(
                "Energy",
                0.0, 1.0, 0.5
            )

            audio_preferences["acousticness"] = st.slider(
                "Acousticness",
                0.0, 1.0, 0.5
            )

            audio_preferences["instrumentalness"] = st.slider(
                "Instrumentalness",
                0.0, 1.0, 0.5
            )

        with col2:

            audio_preferences["valence"] = st.slider(
                "Mood / Valence",
                0.0, 1.0, 0.5
            )

            audio_preferences["loudness"] = st.slider(
                "Loudness (dB)",
                float(scaler.data_min_[2]),
                float(scaler.data_max_[2]),
                float(
                    scaler.data_min_[2]
                    + scaler.data_range_[2] / 2
                )
            )

            audio_preferences["tempo"] = st.slider(
                "Tempo (BPM)",
                float(scaler.data_min_[6]),
                float(scaler.data_max_[6]),
                float(
                    scaler.data_min_[6]
                    + scaler.data_range_[6] / 2
                )
            )


# ==========================================================
# 13. RECOMMENDATION ENGINE
# ==========================================================

def generate_recommendations(
    selected_artists,
    selected_genres,
    selected_songs,
    use_audio,
    audio_preferences,
    top_n
):

    if not (
        selected_artists
        or selected_genres
        or selected_songs
        or use_audio
    ):

        return None

    # ------------------------------------------------------
    # GENRE PREFERENCES
    # ------------------------------------------------------

    genre_documents = []

    genre_documents.extend(
        selected_genres
    )

    for artist in selected_artists:

        profile = get_artist_profile(
            artist
        )

        if profile is not None:

            genre_documents.append(
                str(profile["track_genre"])
            )

    for artist, song in selected_songs:

        matches = track_data[
            (
                track_data["artists"].str.casefold()
                == artist.casefold()
            )
            &
            (
                track_data["track_name"]
                == song
            )
        ]

        if not matches.empty:

            genre_documents.append(
                str(matches.iloc[0]["track_genre"])
            )

    # ------------------------------------------------------
    # AUDIO PREFERENCES
    # ------------------------------------------------------

    audio_vectors = []

    for artist in selected_artists:

        profile = get_artist_profile(
            artist
        )

        if profile is not None:

            audio_vectors.append(
                get_audio_vector(profile)
            )

    for artist, song in selected_songs:

        matches = track_data[
            (
                track_data["artists"].str.casefold()
                == artist.casefold()
            )
            &
            (
                track_data["track_name"]
                == song
            )
        ]

        if not matches.empty:

            audio_vectors.append(
                get_audio_vector(matches.iloc[0])
            )

    if use_audio:

        audio_vectors.append(
            np.array([
                audio_preferences[column]
                for column in AUDIO_COLUMNS
            ], dtype=float)
        )

    # ------------------------------------------------------
    # GENRE SIMILARITY
    # ------------------------------------------------------

    genre_scores = None

    if genre_documents:

        genre_text = " ".join(
            genre_documents
        )

        user_genre_vector = tfidf.transform(
            [genre_text]
        )

        genre_scores = cosine_similarity(
            user_genre_vector,
            genre_matrix
        ).flatten()

    # ------------------------------------------------------
    # AUDIO SIMILARITY
    # ------------------------------------------------------

    audio_scores = None

    if audio_vectors:

        user_audio = np.mean(
            audio_vectors,
            axis=0
        ).reshape(1, -1)

        user_audio_scaled = scaler.transform(
            user_audio
        )

        audio_scores = (
            calculate_audio_similarity(
                user_audio_scaled,
                scaled_audio
            ) / 100
        )

    # ------------------------------------------------------
    # HYBRID SIMILARITY
    # ------------------------------------------------------

    if (
        genre_scores is not None
        and audio_scores is not None
    ):

        final_scores = (
            0.70 * genre_scores
            +
            0.30 * audio_scores
        )

    elif genre_scores is not None:

        final_scores = genre_scores

    elif audio_scores is not None:

        final_scores = audio_scores

    else:

        return None

    # ------------------------------------------------------
    # REMOVE SELECTED ARTIST
    # ------------------------------------------------------

    selected_names = {
        artist.casefold()
        for artist in selected_artists
    }

    # ------------------------------------------------------
    # RANK RECOMMENDATIONS
    # ------------------------------------------------------

    sorted_indices = np.argsort(
        final_scores
    )[::-1]

    recommendations = []

    seen_artists = set()

    for idx in sorted_indices:

        artist = artist_names.iloc[idx]

        if not artist or artist.lower() == "nan":
            continue

        if artist.casefold() in selected_names:
            continue

        if artist.casefold() in seen_artists:
            continue

        seen_artists.add(
            artist.casefold()
        )

        recommendations.append({

            "artist": artist,

            "genre": artist_data.iloc[idx]["track_genre"],

            "similarity": round(
                float(final_scores[idx]) * 100,
                2
            )

        })

        if len(recommendations) >= top_n:
            break

    return recommendations


# ==========================================================
# 14. RECOMMENDATION SETTINGS
# ==========================================================

st.divider()

col1, col2 = st.columns([3, 1])

with col1:

    st.html("""
    <div class="section-title">
        Ready to discover?
    </div>

    <div class="section-description">
        Find artists that match your musical personality.
    </div>
    """)

with col2:

    top_n = st.selectbox(
        "Number of recommendations",
        [5, 10, 15, 20],
        index=1
    )


# ==========================================================
# 15. DISCOVER BUTTON
# ==========================================================

if generate:

    if artist_input.strip() and not selected_artists:

        st.warning(
            "Please enter an artist that exists in our dataset."
        )

    elif not (
        selected_artists
        or selected_genres
        or selected_songs
        or use_audio
    ):

        st.warning(
            "Please select at least one music preference."
        )

    else:

        with st.spinner(
            "Finding music that matches your taste..."
        ):

            recommendations = generate_recommendations(
                selected_artists,
                selected_genres,
                selected_songs,
                use_audio,
                audio_preferences,
                top_n
            )

        if recommendations:

            st.session_state["recommendations"] = (
                recommendations
            )

        else:

            st.session_state.pop(
                "recommendations",
                None
            )

            st.warning(
                "No suitable recommendations found. "
                "Try different preferences."
            )


# ==========================================================
# 16. DISPLAY RECOMMENDATIONS
# ==========================================================

def display_recommendations(recommendations):

    st.divider()

    st.html("""
    <div class="section-label">
        CURATED FOR YOU
    </div>

    <div class="section-title">
        Your next favourites.
    </div>

    <div class="section-description">
        Artists selected according to your musical preferences.
    </div>
    """)

    if not recommendations:

        st.warning(
            "No recommendations found."
        )

        return

    columns = st.columns(2, gap="large")

    for index, recommendation in enumerate(
        recommendations
    ):

        artist = recommendation["artist"]

        genre = recommendation["genre"]

        similarity = recommendation["similarity"]

        safe_artist = html.escape(
            artist.title()
        )

        safe_genre = html.escape(
            str(genre)
        )

        with columns[index % 2]:

            card_html = f"""
            <div class="artist-card">
                <div class="cover-art">{html.escape(artist[:1].upper())}</div>
                <div class="artist-details">
                    <div class="artist-rank">MATCH {index + 1:02d}</div>
                    <div class="artist-name">{safe_artist}</div>
                    <div class="artist-genres">{safe_genre}</div>
                    <div class="match-score">{similarity:.1f}% match</div>
                </div>
            </div>
            """

            st.html(card_html)

            # Popular songs

            artist_tracks = track_data[
                track_data["artists"].str.casefold()
                == artist.casefold()
            ].copy()

            if not artist_tracks.empty:

                artist_tracks["popularity"] = pd.to_numeric(
                    artist_tracks["popularity"],
                    errors="coerce"
                ).fillna(0)

                artist_tracks = (
                    artist_tracks
                    .sort_values(
                        by="popularity",
                        ascending=False
                    )
                    .drop_duplicates(
                        subset=["track_name"]
                    )
                    .head(3)
                )

                st.caption("POPULAR TRACKS")

                for _, song in artist_tracks.iterrows():

                    track_name = str(
                        song["track_name"]
                    )

                    st.markdown(
                        f"**{html.escape(track_name)}**"
                    )

                    track_id = str(
                        song.get("track_id", "")
                    ).strip()

                    if (
                        track_id
                        and track_id.lower() != "nan"
                    ):

                        st.markdown(
                            f"[Listen on Spotify ↗](https://open.spotify.com/track/{track_id})"
                        )

            else:

                st.caption(
                    "No song information available."
                )


if "recommendations" in st.session_state:

    display_recommendations(
        st.session_state["recommendations"]
    )

    st.write("")

    recommendations_df = pd.DataFrame(
        st.session_state["recommendations"]
    )

    st.download_button(
        "DOWNLOAD RECOMMENDATIONS",
        data=recommendations_df.to_csv(
            index=False
        ),
        file_name="musify_recommendations.csv",
        mime="text/csv"
    )


# ==========================================================
# 17. FOOTER
# ==========================================================

st.divider()

st.html("""
<div class="footer">

    <div class="footer-brand">
        MUSIFY
    </div>

    <div class="footer-subtitle">
        MUSIC DISCOVERY
    </div>

    <div class="footer-description">
        DISCOVER MUSIC THAT FEELS LIKE YOU.
    </div>

</div>
""")
