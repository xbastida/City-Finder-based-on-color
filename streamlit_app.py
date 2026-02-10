from __future__ import annotations

from pathlib import Path
import re

import streamlit as st
from PIL import Image

from city_to_color import matching


BASE_DIR = Path(__file__).parent
CITY_DIR = BASE_DIR / "city_to_color"
PALETTES_DIR = CITY_DIR / "palettes_categorical"
SAT_DIR = CITY_DIR / "satellite_images_no_adapt"


def safe_city_filename(city_display: str) -> str:
    # Match your dataset naming: spaces -> underscores (accents preserved)
    return city_display.strip().replace(" ", "_")


def display_city_name(city_key: str) -> str:
    return city_key.replace("_", " ")


def list_city_keys() -> list[str]:
    keys = []
    for p in sorted(SAT_DIR.glob("*.png")):
        keys.append(p.stem)
    return keys


def parse_palette_txt(path: Path) -> dict[str, str]:
    """
    Returns { "Warm": "#RRGGBB", ... } for 5 categories if present.
    """
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    out: dict[str, str] = {}
    for cat in matching.CATEGORIES:
        m = re.search(rf"{cat}\s*:\s*(#[0-9a-fA-F]{{6}})", text, re.IGNORECASE)
        if m:
            out[cat] = m.group(1).lower()
    return out


@st.cache_data
def load_db() -> dict:
    return matching.load_city_database_from_folder(PALETTES_DIR)


def show_city_assets(city_key: str) -> None:
    sat_path = SAT_DIR / f"{city_key}.png"
    pal_img_path = PALETTES_DIR / f"{city_key}_categorical.png"
    pal_txt_path = PALETTES_DIR / f"{city_key}_categorical.txt"

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Satellite image")
        if sat_path.exists():
            st.image(Image.open(sat_path), use_container_width=True)
        else:
            st.warning(f"Missing: `{sat_path}`")

    with col2:
        st.subheader("Palette image")
        if pal_img_path.exists():
            st.image(Image.open(pal_img_path), use_container_width=True)
        else:
            st.warning(f"Missing: `{pal_img_path}`")

    palette = parse_palette_txt(pal_txt_path)
    if palette:
        st.subheader("Palette (hex)")
        cols = st.columns(5)
        for i, cat in enumerate(matching.CATEGORIES):
            hx = palette.get(cat, "#000000")
            with cols[i]:
                st.markdown(f"**{cat}**")
                st.color_picker("", value=hx, disabled=True, key=f"show_{city_key}_{cat}")
                st.code(hx)
    else:
        st.info("Palette hex codes not found in the txt.")


def main() -> None:
    st.set_page_config(page_title="City Finder (by color)", layout="wide")
    st.title("City Finder (by color)")

    city_keys = list_city_keys()
    db = load_db()

    page = st.sidebar.radio(
        "Page",
        ["City → satellite + palette", "Palette → best matching city"],
    )

    if page == "City → satellite + palette":
        st.write("Look up a city and view its satellite image + 5-color palette.")

        # Searchable selectbox of display names
        display_names = [display_city_name(k) for k in city_keys]
        selected_display = st.selectbox("City", options=display_names, index=0)
        city_key = safe_city_filename(selected_display)
        show_city_assets(city_key)
        return

    # Page 2
    st.write("Pick 5 colors (Warm/Cool/Nature/Bright/Neutral) or select a city, then see the top 5 matches + scores.")

    mode = st.radio("Input", ["Pick five colors", "Use a city's palette"], horizontal=True)

    user_palette: dict[str, str] = {}
    if mode == "Use a city's palette":
        display_names = [display_city_name(k) for k in city_keys]
        selected_display = st.selectbox("Source city", options=display_names, index=0)
        city_key = safe_city_filename(selected_display)
        pal_txt_path = PALETTES_DIR / f"{city_key}_categorical.txt"
        user_palette = parse_palette_txt(pal_txt_path)
        if user_palette:
            st.caption("Using this city's palette as the query:")
            cols = st.columns(5)
            for i, cat in enumerate(matching.CATEGORIES):
                hx = user_palette.get(cat, "#000000")
                with cols[i]:
                    st.markdown(f"**{cat}**")
                    st.color_picker("", value=hx, disabled=True, key=f"query_city_{city_key}_{cat}")
                    st.code(hx)
        else:
            st.error("Could not read palette txt for that city.")
    else:
        st.caption("Pick 5 colors:")
        cols = st.columns(5)
        defaults = {"Warm": "#786e5a", "Cool": "#4d5a62", "Nature": "#3f4835", "Bright": "#e2d7c2", "Neutral": "#505545"}
        for i, cat in enumerate(matching.CATEGORIES):
            with cols[i]:
                user_palette[cat] = st.color_picker(cat, value=defaults[cat], key=f"picker_{cat}")

    if not db:
        st.error("City database is empty. Check `city_to_color/palettes_categorical/`.")
        return

    if st.button("Find best matches", type="primary"):
        best_city, best_score, leaderboard = matching.find_closest_city(user_palette, db)
        st.subheader("Top 5 matches")
        top5 = leaderboard[:5]

        st.table(
            [
                {"rank": i + 1, "city": display_city_name(c), "score": float(f"{s:.2f}")}
                for i, (c, s) in enumerate(top5)
            ]
        )

        st.subheader(f"Best match: {display_city_name(best_city)} (score {best_score:.2f})")
        show_city_assets(best_city)


if __name__ == "__main__":
    main()


