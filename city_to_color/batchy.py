import argparse
import json
import os
import re
import textwrap
import time
import base64
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --- CONFIGURATION ---

# 1. PASTE YOUR QUBRID API KEY HERE
#    Get it from: https://platform.qubrid.com/api-keys
QUBRID_API_KEY = "k_cfed94e8bb71.doQuUHidWA4x45JaeMwlqMVralAA_eOs4Y6FAFpZoE_oUkTxyIdqQQ" 

# 2. QUBRID API URL (This is the standard endpoint for their platform)
#    According to their docs, this is the base for chat completions
QUBRID_BASE_URL = "https://platform.qubrid.com/api/v1/qubridai"

# 3. CHOOSE YOUR MODEL
#    Check https://platform.qubrid.com/playground to see exact model names.
#    Common examples on Qubrid: "openai/gpt-oss-120b", "Qwen/Qwen2.5-VL-72B-Instruct", etc.
#    (Make sure to pick a model that supports VISION/IMAGES)
QUBRID_MODEL = "Mistral 7B" 


# Import OpenAI Client (Standard for Qubrid/VLLM endpoints)
try:
    from openai import OpenAI
except ImportError:
    raise RuntimeError("Missing library. Install with: pip install openai")

CITY_NAMES = [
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

CATEGORY_ORDER = ["warm", "cold", "nature", "bright", "neutral"]

@dataclass(frozen=True)
class PaletteColor:
    category: str
    hex: str
    name: str
    description: str

def safe_city_filename(city: str) -> str:
    return city.replace(" ", "_")

def _normalize_hex(h: str) -> str | None:
    if not h: return None
    h = h.strip()
    if not h.startswith("#"): h = "#" + h
    if re.fullmatch(r"#[0-9a-fA-F]{6}", h): return h.lower()
    return None

def parse_base_palette_txt(palette_path: Path) -> dict[str, str]:
    label_map = {"Warm": "warm", "Cool": "cold", "Nature": "nature", "Bright": "bright", "Neutral": "neutral"}
    out: dict[str, str] = {}
    raw_text = palette_path.read_text(encoding="utf-8", errors="replace")
    for line in raw_text.splitlines():
        for key, label in label_map.items():
            if line.strip().startswith(key):
                match = re.search(r"(#[0-9a-fA-F]{6})", line)
                if match:
                    norm = _normalize_hex(match.group(1))
                    if norm: out[label] = norm
    return out

def extract_json_object(text: str) -> dict | None:
    if not text: return None
    text = text.strip()
    # Try to find JSON block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        chunk = text[start : end + 1]
        try:
            return json.loads(chunk)
        except Exception:
            return None
    return None

def parse_llm_palette(text: str) -> list[PaletteColor]:
    obj = extract_json_object(text)
    if isinstance(obj, dict) and isinstance(obj.get("colors"), list):
        colors: list[PaletteColor] = []
        for c in obj["colors"]:
            if not isinstance(c, dict): continue
            category = str(c.get("category", "")).strip().lower()
            hx = _normalize_hex(str(c.get("hex", "")).strip())
            name = str(c.get("name", "")).strip()
            desc = str(c.get("description", "")).strip()
            if category and hx:
                colors.append(PaletteColor(category=category, hex=hx, name=name or category.title(), description=desc))
        return colors
    return []

def rgb_from_hex(hx: str) -> tuple[int, int, int]:
    hx = hx.lstrip("#")
    return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)

def postprocess_palette(model_colors: list[PaletteColor], base_palette: dict[str, str]) -> list[PaletteColor]:
    by_cat: dict[str, PaletteColor] = {}
    for c in model_colors:
        if c.category in CATEGORY_ORDER and c.hex:
            by_cat[c.category] = c

    # Fill missing with base
    for cat in CATEGORY_ORDER:
        if cat not in by_cat:
            base_hex = base_palette.get(cat)
            if base_hex:
                by_cat[cat] = PaletteColor(category=cat, hex=base_hex, name=cat.title(), description="")

    out: list[PaletteColor] = []
    for cat in CATEGORY_ORDER:
        c = by_cat.get(cat)
        if c:
            out.append(c)
    return out

def save_palette_txt(city: str, colors: list[PaletteColor], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"City: {city}", "=============================="]
    for c in colors:
        lines.append(f"{c.category:<7} {c.hex}  {c.name} — {c.description}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def append_palette_to_master(city: str, colors: list[PaletteColor], master_path: Path) -> None:
    master_path.parent.mkdir(parents=True, exist_ok=True)
    block_lines = [f"City: {city}"]
    for c in colors:
        block_lines.append(json.dumps({
            "category": c.category, "hex": c.hex, "name": c.name, "description": c.description
        }, ensure_ascii=False))
    block_lines.append("")
    with master_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(block_lines))

def render_palette_image(city: str, colors: list[PaletteColor], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1400, 560
    margin, swatch_h = 40, 230
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    try:
        title_font = ImageFont.truetype("arial.ttf", 36)
        font = ImageFont.truetype("arial.ttf", 18)
        font_bold = ImageFont.truetype("arialbd.ttf", 18)
    except:
        title_font = ImageFont.load_default()
        font = ImageFont.load_default()
        font_bold = ImageFont.load_default()

    draw.text((margin, 18), f"{city} — Fine-tuned Palette", fill=(0, 0, 0), font=title_font)
    swatch_w = (width - 2 * margin - 4 * 18) // 5
    x, y = margin, 70
    
    for c in colors[:5]:
        rgb = rgb_from_hex(c.hex)
        draw.rectangle([x, y, x + swatch_w, y + swatch_h], fill=rgb, outline=(30, 30, 30), width=2)
        draw.text((x, y + swatch_h + 14), f"{c.category.upper()}  {c.hex}", fill=(0, 0, 0), font=font_bold)
        draw.text((x, y + swatch_h + 38), c.name, fill=(0, 0, 0), font=font_bold)
        
        # Wrap description
        wrapped = textwrap.wrap(c.description, width=24)
        text_y = y + swatch_h + 60
        for line in wrapped[:3]:
            draw.text((x, text_y), line, fill=(0, 0, 0), font=font)
            text_y += 20
        x += swatch_w + 18
    img.save(out_path)

# --- QUBRID / OPENAI-COMPATIBLE LOGIC ---
def call_qubrid_finetune(client: OpenAI, city: str, satellite_path: Path, palette_img_path: Path, base_palette: dict[str, str]) -> str:
    
    # 1. Convert Images to Base64
    def image_to_base64_url(path):
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode('utf-8')
            return f"data:image/png;base64,{b64}"

    sat_url = image_to_base64_url(satellite_path)
    pal_url = image_to_base64_url(palette_img_path)
    
    # 2. Build the prompt
    base_str = ", ".join([f"{k}: {v}" for k, v in base_palette.items() if k in CATEGORY_ORDER])
    
    prompt_text = f"""
You are an expert colorist. Analyze the first image (Satellite view of {city}) and the second image (Abstract Palette).
Your task: Fine-tune the base palette colors to better match the specific textures and lighting seen in the satellite image.

Base Palette: {base_str}

Return ONLY valid JSON with this exact schema:
{{
  "city": "{city}",
  "colors": [
    {{"category": "warm", "hex": "#RRGGBB", "name": "Creative Name", "description": "Why this fits {city}"}},
    {{"category": "cold", "hex": "#RRGGBB", "name": "Creative Name", "description": "Why this fits {city}"}},
    {{"category": "nature", "hex": "#RRGGBB", "name": "Creative Name", "description": "Why this fits {city}"}},
    {{"category": "bright", "hex": "#RRGGBB", "name": "Creative Name", "description": "Why this fits {city}"}},
    {{"category": "neutral", "hex": "#RRGGBB", "name": "Creative Name", "description": "Why this fits {city}"}}
  ]
}}
Do not add markdown formatting. Just the JSON.
"""

    # 3. Call Qubrid API (Standard OpenAI Chat Format)
    response = client.chat.completions.create(
        model=QUBRID_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": sat_url}
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": pal_url}
                    }
                ]
            }
        ],
        max_tokens=1000,
        temperature=0.4
    )
    
    return response.choices[0].message.content

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    # --- API CHECK ---
    if "YOUR_QUBRID_API_KEY" in QUBRID_API_KEY:
        print("❌ Error: Please paste your Qubrid API Key in line 16!")
        return 1
        
    # Initialize OpenAI Client pointing to Qubrid
    client = OpenAI(
        api_key=QUBRID_API_KEY,
        base_url=QUBRID_BASE_URL
    )
    
    # Paths
    base_dir = Path(__file__).parent
    palettes_dir = base_dir / "palettes_categorical"
    satellite_dir = base_dir / "satellite_images_no_adapt"
    
    # Create Output Folders
    out_palettes_dir = base_dir / "city_to_color" / "fine_tuned_palettes"
    out_images_dir = base_dir / "city_to_color" / "fine_tuned_palette_images"
    out_palettes_dir.mkdir(parents=True, exist_ok=True)
    out_images_dir.mkdir(parents=True, exist_ok=True)
    
    master_path = base_dir / "city_to_color" / "fine_tuned_palettes.txt"

    cities = CITY_NAMES[args.start:]
    if args.limit > 0: cities = cities[:args.limit]

    # Clear master file if starting from scratch
    if args.start == 0:
        master_path.write_text("", encoding="utf-8")

    print(f"🚀 Starting Qubrid processing with model: {QUBRID_MODEL}")

    for idx, city in enumerate(cities, start=1):
        safe = safe_city_filename(city)
        print(f"[{idx}/{len(cities)}] Processing {city}...", end=" ", flush=True)

        base_palette_path = palettes_dir / f"{safe}_categorical.txt"
        palette_img_path = palettes_dir / f"{safe}_categorical.png"
        satellite_path = satellite_dir / f"{safe}.png"

        # Check for missing files
        if not (base_palette_path.exists() and palette_img_path.exists() and satellite_path.exists()):
            print("❌ Missing files (txt, png or satellite). Skipping.")
            continue

        base_palette = parse_base_palette_txt(base_palette_path)

        try:
            # CALL QUBRID
            json_text = call_qubrid_finetune(client, city, satellite_path, palette_img_path, base_palette)
            
            # Parse & Save
            parsed = parse_llm_palette(json_text)
            final_colors = postprocess_palette(parsed, base_palette=base_palette)
            
            save_palette_txt(city, final_colors, out_palettes_dir / f"{safe}_fine_tuned.txt")
            append_palette_to_master(city, final_colors, master_path)
            render_palette_image(city, final_colors, out_images_dir / f"{safe}_fine_tuned.png")
            
            print("✅ Done.")
            
        except Exception as e:
            print(f"\n⚠️ Error: {e}")
            time.sleep(2) # Wait a bit on error

    return 0

if __name__ == "__main__":
    raise SystemExit(main())