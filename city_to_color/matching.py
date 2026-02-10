import zipfile
import re
import math
import os
from pathlib import Path

# --- CONFIGURATION ---

current_dir = Path(__file__).parent
INPUT_ZIP_PATH = current_dir / "palettes_categorical.zip"

# The categories to look for in the text file
CATEGORIES = ["Warm", "Cool", "Nature", "Bright", "Neutral"]

def hex_to_rgb(hex_code):
    """Converts #RRGGBB string to a (R, G, B) integer tuple."""
    hex_code = hex_code.lstrip('#')
    return tuple(int(hex_code[i:i+2], 16) for i in (0, 2, 4))

def load_city_database(zip_path):
    """
    Reads the ZIP file and parses every .txt file to build the city database.

    Expected File Format:
    Category      : #HexCode  (RGB: r, g, b)
    """
    city_db = {}

    print(f"Loading database from {zip_path}...")

    if not os.path.exists(zip_path):
        print(f"Error: Zip file not found at {zip_path}")
        return {}

    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            # Filter for text files only
            text_files = [f for f in z.namelist() if f.endswith('.txt')]

            for filename in text_files:
                # Clean city name (remove "_categorical.txt" suffix)
                city_name = filename.replace('_categorical.txt', '').replace('.txt', '')

                # Read content
                content = z.read(filename).decode('utf-8')

                city_colors = {}

                # Parse the file line by line to find categories
                # We use Regex to be safe against variable spacing
                for cat in CATEGORIES:
                    # Regex explanation:
                    # 1. Look for the Category Name (e.g. "Warm")
                    # 2. Look for the colon ":"
                    # 3. Capture the Hex Code (e.g. "#5d5041")
                    # It ignores the (RGB: ...) part since we can calculate that ourselves
                    pattern = f"{cat}\s*:\s*(#[0-9a-fA-F]{{6}})"
                    match = re.search(pattern, content, re.IGNORECASE)

                    if match:
                        hex_code = match.group(1)
                        city_colors[cat] = hex_to_rgb(hex_code)

                # Only add the city to DB if we successfully found all 5 categories
                if len(city_colors) == 5:
                    city_db[city_name] = city_colors
                else:
                    # Optional: Print warning if a file is malformed
                    pass

    except Exception as e:
        print(f"Error reading zip file: {e}")
        return {}

    print(f"Successfully loaded {len(city_db)} cities.")
    return city_db


def load_city_database_from_folder(palettes_dir: Path) -> dict:
    """
    Parses every *_categorical.txt file inside `palettes_categorical/` to build the city database.

    Returns:
      {
        "New_York_City": {"Warm": (r,g,b), "Cool": ..., ...},
        ...
      }
    """
    city_db: dict = {}

    if not palettes_dir.exists():
        return city_db

    txt_files = sorted(palettes_dir.glob("*_categorical.txt"))
    for path in txt_files:
        city_name = path.name.replace("_categorical.txt", "").replace(".txt", "")
        content = path.read_text(encoding="utf-8", errors="replace")

        city_colors = {}
        for cat in CATEGORIES:
            pattern = f"{cat}\\s*:\\s*(#[0-9a-fA-F]{{6}})"
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                hex_code = match.group(1)
                city_colors[cat] = hex_to_rgb(hex_code)

        if len(city_colors) == 5:
            city_db[city_name] = city_colors

    return city_db

def calculate_similarity(color1_rgb, color2_rgb):
    """
    Calculates the Euclidean distance between two colors.
    """
    r1, g1, b1 = color1_rgb
    r2, g2, b2 = color2_rgb

    # Standard Euclidean distance formula: sqrt((r2-r1)^2 + ...)
    distance = math.sqrt((r1 - r2)**2 + (g1 - g2)**2 + (b1 - b2)**2)
    return distance

def find_closest_city(user_palette_hex, city_db):
    """
    Compares the user's 5 selected hex codes against every city in the database.
    Returns the best match.
    """
    best_city = None
    lowest_score = float('inf') # Lower score = better match (0 is perfect)

    leaderboard = []

    for city_name, city_rgb_dict in city_db.items():
        total_distance = 0

        # Calculate total error across all 5 categories
        for cat in CATEGORIES:
            user_hex = user_palette_hex.get(cat)
            if not user_hex:
                continue # Skip if user didn't select this category (shouldn't happen in full app)

            user_rgb = hex_to_rgb(user_hex)
            city_rgb = city_rgb_dict[cat]

            # Add the distance for this category to the total city score
            total_distance += calculate_similarity(user_rgb, city_rgb)

        leaderboard.append((city_name, total_distance))

        if total_distance < lowest_score:
            lowest_score = total_distance
            best_city = city_name

    # Sort leaderboard to show runners up
    leaderboard.sort(key=lambda x: x[1])

    return best_city, lowest_score, leaderboard

# --- RUNNING THE MATCH ---
if __name__ == "__main__":

    # 1. Load the database
    database = load_city_database(INPUT_ZIP_PATH)

    if database:
        # 2. SIMULATE USER SELECTION
        # These are the 5 colors the user "picked" on the slider
        # (I entered random colors here, change them to test!)
        user_selection = {
            "Warm":    "#786e5a",
            "Cool":    "#4d5a62",
            "Nature":  "#3f4835",
            "Bright":  "#e2d7c2",
            "Neutral": "#505545"
        }

        print("\n--- User Selected Palette ---")
        for cat, color in user_selection.items():
            print(f"{cat:<10}: {color}")

        # 3. Find the Match
        match, score, top_results = find_closest_city(user_selection, database)

        print("\n" + "="*40)
        print(f"BEST MATCH: {match}")
        print("="*40)
        print(f"Total Difference Score: {score:.2f} (0 is exact match)\n")

        print("--- Top 5 Closest Cities ---")
        for i, (city, sc) in enumerate(top_results[:5]):
            print(f"{i+1}. {city:<20} (Score: {sc:.2f})")
