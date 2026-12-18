"""Streamlit interface for cricket-player face identification."""

from __future__ import annotations

import html
from io import BytesIO

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.config import (
    DEFAULT_TOP_K,
    UNKNOWN_SIMILARITY_METHOD,
    UNKNOWN_SIMILARITY_THRESHOLD,
    UNKNOWN_SIMILARITY_THRESHOLD_MAX,
    UNKNOWN_SIMILARITY_THRESHOLD_MIN,
)
from src.predict import annotate_image, identify_faces, load_runtime

st.set_page_config(page_title="Indian Cricket Face ID", page_icon="🏏", layout="wide")


@st.cache_resource
def cached_runtime():
    return load_runtime()


st.title("Indian Cricket Team Member Face Identification")
st.caption(
    "Upload a photo to identify faces among the players represented in the training dataset."
)
st.info(
    "This project recognizes only the players in its training set. "
    "Faces with low cosine similarity to the predicted player's training references "
    "are labeled Unknown."
)
st.caption(
    "Uploads are processed in memory and not saved. Images are downscaled to a "
    "maximum 1280-pixel longest side before face detection."
)

default_threshold = UNKNOWN_SIMILARITY_THRESHOLD
if default_threshold is None:
    st.error(
        "Unknown similarity threshold is not configured. "
        "Run `python -m src.unknown` first."
    )
    st.stop()

threshold = st.sidebar.slider(
    "Unknown cosine-similarity threshold",
    min_value=UNKNOWN_SIMILARITY_THRESHOLD_MIN,
    max_value=UNKNOWN_SIMILARITY_THRESHOLD_MAX,
    value=float(default_threshold),
    step=0.01,
    help=(
        "Predictions with lower cosine similarity to the predicted class's "
        f"{UNKNOWN_SIMILARITY_METHOD.replace('_', ' ')} reference are labeled Unknown."
    ),
)

try:
    runtime = cached_runtime()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=("jpg", "jpeg", "png", "webp"),
)
if uploaded_file is not None:
    try:
        image = Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        st.error(f"Could not read the uploaded image: {error}")
        st.stop()

    with st.spinner("Detecting and identifying faces..."):
        try:
            original, predictions = identify_faces(
                image, runtime, threshold=threshold, top_k=DEFAULT_TOP_K
            )
        except (RuntimeError, ValueError) as error:
            st.error(str(error))
            st.stop()

    if not predictions:
        st.info("No face found in this image.")
    else:
        st.image(
            annotate_image(original, predictions),
            caption="Detected faces and predictions",
            width="stretch",
        )
        for result in predictions:
            st.subheader(
                f"Face {result['face_index']}: {result['predicted_name']} "
                f"({result['confidence']:.1%})"
            )
            st.caption(
                "Bounding box (left, top, right, bottom): "
                f"{result['bbox']}"
            )
            st.caption(
                "Cosine similarity to the predicted-class training reference "
                f"({result['similarity_method']}): "
                f"{result['cosine_similarity']:.3f}"
            )
            candidate_rows = "".join(
                "<tr>"
                f"<td>{html.escape(candidate['display_name'])}</td>"
                f"<td>{candidate['confidence']:.1%}</td>"
                "</tr>"
                for candidate in result["candidates"]
            )
            st.markdown(
                "<table>"
                "<thead><tr><th>Candidate</th><th>Confidence</th></tr></thead>"
                f"<tbody>{candidate_rows}</tbody>"
                "</table>",
                unsafe_allow_html=True,
            )
