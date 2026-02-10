import requests
import random
import math
import time
from pathlib import Path
from PIL import Image
from io import BytesIO

# =========================
# CONFIG
# =========================
MAPILLARY_TOKEN = "MLY|26474653938804660|d828f973fc29f998b51e942dadf72a51"
HEADERS = {"Authorization": f"OAuth {MAPILLARY_TOKEN}"}

N_IMAGES_PER_CITY = 1          # number of images per city
MAX_OFFSET_METERS = 1000       # maximum offset from city center
SLEEP_SECONDS = 0.3            # delay between API calls

# =========================
# GEOCODING (OpenStreetMap)
# =========================
def geocode_city(city):
    url = "https://nominatim.openstreetmap.org/search"
    params = {"q": city, "format": "json", "limit": 1}
    headers = {"User-Agent": "city-streetview-script"}

    r = requests.get(url, params=params, headers=headers)
    if r.status_code != 200 or not r.json():
        return None

    lat = float(r.json()[0]["lat"])
    lon = float(r.json()[0]["lon"])
    return lat, lon

# =========================
# POINT SAMPLING
# =========================
def generate_points(lat, lon, n, max_offset_m):
    points = []
    for _ in range(n):
        dlat = random.uniform(-max_offset_m, max_offset_m) / 111_000
        dlon = random.uniform(-max_offset_m, max_offset_m) / (
            111_000 * math.cos(math.radians(lat))
        )
        points.append((lat + dlat, lon + dlon))
    return points

# =========================
# MAPILLARY IMAGE FETCH
# =========================
def get_one_image(lat, lon):
    for radius in [100, 300, 600, 1000]:
        params = {
            "fields": "id,thumb_1024_url",
            "closeto": f"{lon},{lat}",
            "radius": radius,
            "limit": 1
        }

        r = requests.get("https://graph.mapillary.com/images", params=params, headers=HEADERS)
        if r.status_code == 200:
            data = r.json().get("data", [])
            if data:
                img_url = data[0]["thumb_1024_url"]
                img_response = requests.get(img_url)
                if img_response.status_code == 200:
                    return Image.open(BytesIO(img_response.content)).convert("RGB")
        time.sleep(SLEEP_SECONDS)

    return None

# =========================
# CITY PIPELINE
# =========================
def get_images_for_city(city, n_images):
    coords = geocode_city(city)
    if not coords:
        print(f"Could not geocode city: {city}")
        return []

    lat, lon = coords
    points = generate_points(lat, lon, n_images * 3, MAX_OFFSET_METERS)

    images = []
    for p_lat, p_lon in points:
        if len(images) == n_images:
            break

        img = get_one_image(p_lat, p_lon)
        if img:
            images.append(img)

        time.sleep(SLEEP_SECONDS)

    return images

# =========================
# MAIN
# =========================
cities = [
    "New York City",
    "Paris"
]

results = {}

img = get_one_image(40.7580, -73.9855)  # Times Square
img.show()