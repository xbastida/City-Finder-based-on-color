"""
Single-city Gemini call (legacy).

Prefer running `city_to_color/batch_finetune_and_render.py` which:
- loops all cities
- saves fine-tuned palettes to txt
- renders a local (Pillow) swatch image with the 5 colors + descriptions
"""

import os
from pathlib import Path

from google import genai
from google.genai.types import Part

from city_to_color.batch_finetune_and_render import build_prompt, parse_base_palette_txt, safe_city_filename


def main() -> int:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in your environment before running.")

    client = genai.Client(api_key=api_key)
    current_dir = Path(__file__).parent

    city = "Copenhagen"
    safe = safe_city_filename(city)

    satellite_path = (current_dir / "satellite_images_no_adapt" / f"{safe}.png").absolute()
    palette_img_path = (current_dir / "palettes_categorical" / f"{safe}_categorical.png").absolute()
    palette_txt_path = current_dir / "palettes_categorical" / f"{safe}_categorical.txt"

    base_palette = parse_base_palette_txt(palette_txt_path)

    contents = [
        build_prompt(city, base_palette),
        Part.from_bytes(data=satellite_path.read_bytes(), mime_type="image/png"),
        Part.from_bytes(data=palette_img_path.read_bytes(), mime_type="image/png"),
    ]

    print("Sending request to Gemini...")
    response = client.models.generate_content(model="gemini-1.5-flash", contents=contents)
    print(response.text)
    return 0



city_names = [
    "New York City", "Boston", "Miami", "Chicago", "Los Angeles", "San Francisco", "Seattle", "Austin", "Denver", "Atlanta",
    "Toronto", "Montreal", "Vancouver", "Calgary", "Ottawa",
    "Mexico City", "Guadalajara",
    "Bogotá", "Medellín",
    "Lima", "Cusco",
    "Santiago", "Valparaíso",
    "Buenos Aires", "Córdoba",
    "São Paulo", "Rio de Janeiro", "Belo Horizonte",
    "Montevideo", "La Paz",
    "London", "Manchester", "Dublin",
    "Paris", "Lyon",
    "Brussels", "Amsterdam",
    "Berlin", "Munich",
    "Zurich", "Vienna",
    "Milan", "Rome",
    "Madrid", "Barcelona", "Valencia",
    "Lisbon", "Porto",
    "Copenhagen", "Stockholm", "Oslo", "Helsinki",
    "Prague", "Warsaw", "Athens",
    "Cairo", "Alexandria",
    "Casablanca", "Marrakech",
    "Tunis", "Algiers",
    "Dakar", "Accra", "Lagos", "Abuja",
    "Nairobi", "Addis Ababa", "Kigali",
    "Johannesburg", "Cape Town",
    "Istanbul", "Ankara",
    "Tel Aviv", "Jerusalem",
    "Dubai", "Abu Dhabi", "Doha", "Riyadh", "Jeddah", "Amman",
    "Tokyo", "Osaka", "Kyoto",
    "Seoul", "Busan",
    "Beijing", "Shanghai", "Hong Kong",
    "Singapore", "Bangkok",
    "Sydney", "Melbourne", "Brisbane", "Auckland", "Wellington",
    "Delhi", "Mumbai", "Bangalore",
    "Jakarta", "Manila"
]


if __name__ == "__main__":
    raise SystemExit(main())
