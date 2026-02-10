import argparse
import json
import os
import re
import textwrap
import time
import colorsys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from google import genai
    from google.genai.types import Part
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "Missing Gemini SDK. Install with: pip install -r requirements.txt\n"
        f"Original error: {e}"
    )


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
    if not h:
        return None
    h = h.strip()
    if not h.startswith("#"):
        h = "#" + h
    if re.fullmatch(r"#[0-9a-fA-F]{6}", h):
        return h.lower()
    return None


def parse_base_palette_txt(palette_path: Path) -> dict[str, str]:
    """
    Parses lines like:
      Warm      : #5d5041  (RGB: 93, 80, 65)
    Returns mapping in canonical categories: warm/cold/nature/bright/neutral
    """
    label_map = {"Warm": "warm", "Cool": "cold", "Nature": "nature", "Bright": "bright", "Neutral": "neutral"}
    out: dict[str, str] = {}

    raw_text = palette_path.read_text(encoding="utf-8", errors="replace")
    for line in raw_text.splitlines():
        for key, label in label_map.items():
            if line.strip().startswith(key):
                match = re.search(r"(#[0-9a-fA-F]{6})", line)
                if match:
                    norm = _normalize_hex(match.group(1))
                    if norm:
                        out[label] = norm
    return out


def build_prompt(city: str, base_palette: dict[str, str]) -> str:
    base_str = ", ".join([f"{k}: {v}" for k, v in base_palette.items() if k in CATEGORY_ORDER])
    return (
        "You are fine-tuning a 5-color palette for a city based on a satellite image and an existing palette image.\n"
        f"City: {city}\n"
        f"Base palette: {base_str}\n\n"
        "Return ONLY valid JSON (no markdown, no backticks), with this exact schema:\n"
        "{\n"
        '  "city": "...",\n'
        '  "colors": [\n'
        '    {"category":"warm|cold|nature|bright|neutral","hex":"#RRGGBB","name":"Short Name","description":"Short city-relevant description"},\n'
        "    ... total 5 items ...\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Exactly 5 colors, one per category.\n"
        "- Hex MUST be #RRGGBB.\n"
        "- Names and descriptions must be short and relevant to the city.\n"
    )


def extract_json_object(text: str) -> dict | None:
    """
    Tries to extract the first JSON object from free-form output.
    """
    if not text:
        return None
    text = text.strip()
    try:
        if text.startswith("{") and text.endswith("}"):
            return json.loads(text)
    except Exception:
        pass

    # Fallback: find a {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        chunk = text[start : end + 1]
        try:
            return json.loads(chunk)
        except Exception:
            return None
    return None


def parse_gemini_palette(text: str) -> list[PaletteColor]:
    """
    Best-effort parsing of the model response.
    """
    obj = extract_json_object(text)
    if isinstance(obj, dict) and isinstance(obj.get("colors"), list):
        colors: list[PaletteColor] = []
        for c in obj["colors"]:
            if not isinstance(c, dict):
                continue
            category = str(c.get("category", "")).strip().lower()
            hx = _normalize_hex(str(c.get("hex", "")).strip())
            name = str(c.get("name", "")).strip()
            desc = str(c.get("description", "")).strip()
            if category and hx:
                colors.append(PaletteColor(category=category, hex=hx, name=name or category.title(), description=desc))
        return colors

    # Regex fallback: extract 5 hexes, synthesize basic names/descriptions
    hexes = re.findall(r"#[0-9a-fA-F]{6}", text or "")
    out: list[PaletteColor] = []
    for i, hx in enumerate(hexes[:5]):
        norm = _normalize_hex(hx)
        if norm:
            cat = CATEGORY_ORDER[i] if i < len(CATEGORY_ORDER) else f"color{i+1}"
            out.append(PaletteColor(category=cat, hex=norm, name=cat.title(), description=""))
    return out


def rgb_from_hex(hx: str) -> tuple[int, int, int]:
    hx = hx.lstrip("#")
    return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)


def color_distance(a: str, b: str) -> float:
    ar, ag, ab = rgb_from_hex(a)
    br, bg, bb = rgb_from_hex(b)
    return ((ar - br) ** 2 + (ag - bg) ** 2 + (ab - bb) ** 2) ** 0.5


def postprocess_palette(
    model_colors: list[PaletteColor],
    base_palette: dict[str, str],
    min_dist: float = 22.0,
) -> list[PaletteColor]:
    """
    Ensures:
    - exactly one per category (warm/cold/nature/bright/neutral)
    - valid hex
    - fills missing categories from base palette
    - avoids duplicates / near-duplicates by falling back to base color if needed
    """
    by_cat: dict[str, PaletteColor] = {}
    for c in model_colors:
        if c.category in CATEGORY_ORDER and c.hex:
            by_cat[c.category] = c

    # Fill missing categories from base palette
    for cat in CATEGORY_ORDER:
        if cat not in by_cat:
            base_hex = base_palette.get(cat)
            if base_hex:
                by_cat[cat] = PaletteColor(category=cat, hex=base_hex, name=cat.title(), description="")

    # Final ordering + distinctness pass
    out: list[PaletteColor] = []
    used_hexes: list[str] = []
    for cat in CATEGORY_ORDER:
        c = by_cat.get(cat)
        if not c:
            continue
        hx = c.hex
        if hx in used_hexes or any(color_distance(hx, u) < min_dist for u in used_hexes):
            # fallback to base (if different)
            fallback = base_palette.get(cat)
            if fallback and fallback not in used_hexes and all(color_distance(fallback, u) >= min_dist for u in used_hexes):
                hx = fallback

        used_hexes.append(hx)
        out.append(PaletteColor(category=cat, hex=hx, name=c.name or cat.title(), description=c.description or ""))

    # If still short, fill with any remaining base colors
    if len(out) < 5:
        for cat in CATEGORY_ORDER:
            if len(out) == 5:
                break
            if any(x.category == cat for x in out):
                continue
            fallback = base_palette.get(cat)
            if fallback:
                out.append(PaletteColor(category=cat, hex=fallback, name=cat.title(), description=""))

    return out[:5]


def _rgb_to_hsv01(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    r, g, b = rgb
    return colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)


def _category_score(category: str, rgb: tuple[int, int, int]) -> float:
    """
    Higher is better. Simple heuristic over HSV + brightness.
    """
    h, s, v = _rgb_to_hsv01(rgb)
    if category == "bright":
        return (v * 1.5) + (0.2 - abs(s - 0.2))
    if category == "neutral":
        return (1.0 - s) + (0.3 - abs(v - 0.45))
    if category == "nature":
        # green-ish hues
        green_dist = min(abs(h - 0.33), abs(h - (0.33 + 1.0)))
        return s + v - green_dist * 2.5
    if category == "warm":
        # reds/oranges/yellows
        warm_dist = min(abs(h - 0.08), abs(h - 0.0), abs(h - 1.0))
        return s + v - warm_dist * 2.0
    if category == "cold":
        # blues
        cold_dist = min(abs(h - 0.58), abs(h - (0.58 + 1.0)))
        return s + v - cold_dist * 2.0
    return 0.0


def _kmeans_colors(pixels: np.ndarray, k: int, seed: int = 0, iters: int = 18) -> np.ndarray:
    """
    Minimal k-means for RGB pixels. pixels: (N,3) float32 in [0,255]
    Returns centers: (k,3) float32
    """
    rng = np.random.default_rng(seed)
    n = pixels.shape[0]
    if n == 0:
        return np.zeros((k, 3), dtype=np.float32)

    # init centers from random pixels
    idx = rng.choice(n, size=min(k, n), replace=False)
    centers = pixels[idx].astype(np.float32)
    if centers.shape[0] < k:
        pad = np.tile(centers[-1:], (k - centers.shape[0], 1))
        centers = np.concatenate([centers, pad], axis=0)

    for _ in range(iters):
        # assign
        d2 = ((pixels[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        # update
        new_centers = centers.copy()
        for j in range(k):
            mask = labels == j
            if mask.any():
                new_centers[j] = pixels[mask].mean(axis=0)
        if np.allclose(new_centers, centers, atol=0.5):
            break
        centers = new_centers
    return centers


def _hex_from_rgb(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    return f"#{r:02x}{g:02x}{b:02x}"


def local_finetune_palette(city: str, satellite_path: Path, base_palette: dict[str, str]) -> list[PaletteColor]:
    """
    Offline palette "fine-tune":
    - extract dominant colors from satellite image (k-means)
    - pick one per category using HSV heuristics
    - blend slightly with base palette to keep semantic categories stable
    - generate short names/descriptions (no Gemini)
    """
    img = Image.open(satellite_path).convert("RGB")
    img = img.resize((220, 220))
    arr = np.asarray(img, dtype=np.float32).reshape(-1, 3)

    # sample to speed up
    if arr.shape[0] > 25_000:
        idx = np.random.default_rng(0).choice(arr.shape[0], size=25_000, replace=False)
        arr = arr[idx]

    centers = _kmeans_colors(arr, k=7, seed=0, iters=20)
    candidates = [tuple(int(x) for x in np.clip(c, 0, 255)) for c in centers]

    chosen_by_cat: dict[str, tuple[int, int, int]] = {}
    for cat in CATEGORY_ORDER:
        best = None
        best_score = -1e9
        for rgb in candidates:
            score = _category_score(cat, rgb)
            if score > best_score:
                best_score = score
                best = rgb
        if best is not None:
            chosen_by_cat[cat] = best

    # Blend with base palette (keeps them close to your original categorical palette)
    def blend(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
        return (
            int(round(a[0] * (1 - t) + b[0] * t)),
            int(round(a[1] * (1 - t) + b[1] * t)),
            int(round(a[2] * (1 - t) + b[2] * t)),
        )

    out: list[PaletteColor] = []
    for cat in CATEGORY_ORDER:
        base_hex = base_palette.get(cat)
        base_rgb = rgb_from_hex(base_hex) if base_hex else None
        picked_rgb = chosen_by_cat.get(cat, base_rgb or (128, 128, 128))
        final_rgb = blend(base_rgb, picked_rgb, 0.35) if base_rgb else picked_rgb
        hx = _hex_from_rgb(final_rgb)

        name = {
            "warm": "Sunlit Stone",
            "cold": "Harbor Steel",
            "nature": "Park Canopy",
            "bright": "Cloud Highlight",
            "neutral": "Urban Concrete",
        }.get(cat, cat.title())
        description = {
            "warm": f"Warm tones seen across rooftops and sunlit surfaces in {city}.",
            "cold": f"Cool shade inspired by water/shadows around {city}.",
            "nature": f"Greens reflecting vegetation patterns around {city}.",
            "bright": f"Bright highlights from light surfaces and clouds over {city}.",
            "neutral": f"Balanced mid-tones common in the built environment of {city}.",
        }.get(cat, f"Color inspired by {city}.")

        out.append(PaletteColor(category=cat, hex=hx, name=f"{city} {name}", description=description))

    # Ensure strict validity / distinctness
    final = postprocess_palette(out, base_palette=base_palette)
    # Restore city-prefixed names/descriptions if postprocess replaced with base palette
    final2: list[PaletteColor] = []
    for c in final:
        # find original meta for this category
        meta = next((x for x in out if x.category == c.category), None)
        final2.append(
            PaletteColor(
                category=c.category,
                hex=c.hex,
                name=(meta.name if meta else c.name),
                description=(meta.description if meta else c.description),
            )
        )
    return final2


def save_palette_txt(city: str, colors: list[PaletteColor], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"City: {city}", "=============================="]
    for c in colors:
        desc_part = f" — {c.description}" if c.description else ""
        lines.append(f"{c.category:<7} {c.hex}  {c.name}{desc_part}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_palette_to_master(city: str, colors: list[PaletteColor], master_path: Path) -> None:
    master_path.parent.mkdir(parents=True, exist_ok=True)
    block_lines = [f"City: {city}"]
    for c in colors:
        block_lines.append(
            json.dumps(
                {
                    "category": c.category,
                    "hex": c.hex,
                    "name": c.name,
                    "description": c.description,
                },
                ensure_ascii=False,
            )
        )
    block_lines.append("")
    with master_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(block_lines))


def render_palette_image(city: str, colors: list[PaletteColor], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width = 1400
    height = 560
    margin = 40
    header_h = 70
    swatch_h = 230
    gap = 18
    n = 5

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Fonts (best-effort on Windows)
    try:
        title_font = ImageFont.truetype("arial.ttf", 36)
        font = ImageFont.truetype("arial.ttf", 18)
        font_bold = ImageFont.truetype("arialbd.ttf", 18)
    except Exception:
        title_font = ImageFont.load_default()
        font = ImageFont.load_default()
        font_bold = ImageFont.load_default()

    draw.text((margin, 18), f"{city} — Fine-tuned Palette", fill=(0, 0, 0), font=title_font)

    swatch_w = (width - 2 * margin - (n - 1) * gap) // n
    x = margin
    y = header_h

    for c in colors[:5]:
        rgb = rgb_from_hex(c.hex)
        draw.rectangle([x, y, x + swatch_w, y + swatch_h], fill=rgb, outline=(30, 30, 30), width=2)

        text_y = y + swatch_h + 14
        # Category + hex
        draw.text((x, text_y), f"{c.category.upper()}  {c.hex}", fill=(0, 0, 0), font=font_bold)
        text_y += 24
        # Name
        draw.text((x, text_y), c.name, fill=(0, 0, 0), font=font_bold)
        text_y += 22
        # Description (wrapped)
        if c.description:
            wrapped = textwrap.wrap(c.description, width=24)
            for line in wrapped[:3]:
                draw.text((x, text_y), line, fill=(0, 0, 0), font=font)
                text_y += 20

        x += swatch_w + gap

    img.save(out_path)


def call_gemini_finetune(
    client: "genai.Client",
    city: str,
    satellite_path: Path,
    palette_img_path: Path,
    base_palette: dict[str, str],
    model: str,
) -> str:
    contents = [
        build_prompt(city, base_palette),
        Part.from_bytes(data=satellite_path.read_bytes(), mime_type="image/png"),
        Part.from_bytes(data=palette_img_path.read_bytes(), mime_type="image/png"),
    ]

    # Some accounts / endpoints don’t expose all model IDs; try fallbacks on 404s.
    candidates = [
        model,
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash-002",
        "gemini-1.5-pro",
    ]

    last_err: Exception | None = None
    for m in candidates:
        try:
            resp = client.models.generate_content(model=m, contents=contents)
            return (getattr(resp, "text", "") or ""), m
        except Exception as e:
            last_err = e
            msg = str(e)
            is_not_found = ("404" in msg) or ("NOT_FOUND" in msg) or ("not found" in msg.lower())
            if is_not_found:
                continue
            raise

    raise RuntimeError(f"All model candidates failed. Last error: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch fine-tune city palettes (Gemini) and render swatch images (local).")
    parser.add_argument("--model", default="gemini-2.0-flash", help="Preferred model id (will auto-fallback on 404s).")
    parser.add_argument("--api-key", default="", help="Gemini API key (preferred: set GEMINI_API_KEY env var).")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not call Gemini. Fine-tune locally from satellite image + base palette and generate descriptions.",
    )
    parser.add_argument("--sleep", type=float, default=0.75, help="Seconds to sleep between Gemini calls.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of cities (0 = all).")
    parser.add_argument("--start", type=int, default=0, help="Start index into the city list.")
    parser.add_argument("--out-palettes", default="city_to_color/fine_tuned_palettes")
    parser.add_argument("--out-images", default="city_to_color/fine_tuned_palette_images")
    parser.add_argument("--master-txt", default="city_to_color/fine_tuned_palettes.txt")
    args = parser.parse_args()

    client = None
    if not args.offline:
        api_key = "AIzaSyCw3DybIkcB_L_vRDEdrM03sCNd3PkPzUw"
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY (or pass --api-key), or run with --offline.")
        client = genai.Client(api_key=api_key)
    base_dir = Path(__file__).parent

    palettes_dir = base_dir / "palettes_categorical"
    satellite_dir = base_dir / "satellite_images_no_adapt"

    out_palettes_dir = Path(args.out_palettes)
    out_images_dir = Path(args.out_images)
    master_path = Path(args.master_txt)

    cities = CITY_NAMES[args.start :]
    if args.limit and args.limit > 0:
        cities = cities[: args.limit]

    # Reset master file each run
    master_path.write_text("", encoding="utf-8")

    for idx, city in enumerate(cities, start=1):
        safe = safe_city_filename(city)

        base_palette_path = palettes_dir / f"{safe}_categorical.txt"
        palette_img_path = palettes_dir / f"{safe}_categorical.png"
        satellite_path = satellite_dir / f"{safe}.png"

        if not base_palette_path.exists():
            print(f"[{idx}/{len(cities)}] Missing base palette txt for {city} -> {base_palette_path}")
            continue
        if not palette_img_path.exists():
            print(f"[{idx}/{len(cities)}] Missing palette image for {city} -> {palette_img_path}")
            continue
        if not satellite_path.exists():
            print(f"[{idx}/{len(cities)}] Missing satellite image for {city} -> {satellite_path}")
            continue

        base_palette = parse_base_palette_txt(base_palette_path)

        if args.offline:
            print(f"[{idx}/{len(cities)}] Offline fine-tuning: {city}")
            final_colors = local_finetune_palette(city, satellite_path=satellite_path, base_palette=base_palette)
        else:
            print(f"[{idx}/{len(cities)}] Gemini fine-tuning: {city}")
            try:
                text, used_model = call_gemini_finetune(
                    client=client,
                    city=city,
                    satellite_path=satellite_path,
                    palette_img_path=palette_img_path,
                    base_palette=base_palette,
                    model=args.model,
                )
                if used_model != args.model:
                    print(f"  (fallback model) Using {used_model}")
            except Exception as e:
                msg = str(e)
                print(f"  Error calling Gemini for {city}: {e}")
                if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                    if "limit: 0" in msg:
                        print("  Quota appears to be 0 for this tier/project. Run with --offline, or enable billing/quota.")
                        return 2
                    print("  Rate limit hit. Try increasing --sleep or rerun with --start to resume.")
                elif "NOT_FOUND" in msg or "404" in msg:
                    print("  Model not found. Try --model gemini-2.0-flash (or let the fallback list handle it).")
                time.sleep(args.sleep)
                continue

            parsed = parse_gemini_palette(text)
            final_colors = postprocess_palette(parsed, base_palette=base_palette)

        per_city_txt = out_palettes_dir / f"{safe}_fine_tuned.txt"
        per_city_img = out_images_dir / f"{safe}_fine_tuned.png"

        save_palette_txt(city, final_colors, per_city_txt)
        append_palette_to_master(city, final_colors, master_path)
        render_palette_image(city, final_colors, per_city_img)

        time.sleep(args.sleep)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


