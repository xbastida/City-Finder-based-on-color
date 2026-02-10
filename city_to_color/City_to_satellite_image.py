import requests
from io import BytesIO
from PIL import Image
from pathlib import Path
import time

# --- CONFIGURATION ---
MAPBOX_TOKEN = "pk.eyJ1IjoieGJhc3RpZGEiLCJhIjoiY21rano4NDY0MTZuNTNqb2VwM3lkYzZzYSJ9.HYATVFtl4zuH-Z2QHBwa3Q"

def get_coordinates(city_name):
    """
    Uses Mapbox Geocoding API to turn a city name into (lat, lon).
    """
    base_url = "https://api.mapbox.com/geocoding/v5/mapbox.places"
    request_url = f"{base_url}/{city_name}.json?access_token={MAPBOX_TOKEN}&limit=1"
    
    try:
        response = requests.get(request_url)
        if response.status_code == 200:
            data = response.json()
            if data['features']:
                center = data['features'][0]['center']
                return center[1], center[0] # Return lat, lon
            else:
                print(f"❌ No coordinates found for '{city_name}'")
                return None
        else:
            print(f"❌ Geocoding Error for {city_name}: {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Connection Error for {city_name}: {e}")
        return None

def get_satellite_image(lat, lon, zoom=13):
    """
    Fetches the static satellite image using the found coordinates.
    """
    width, height = 600, 600
    base_url = "https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static"
    request_url = f"{base_url}/{lon},{lat},{zoom}/{width}x{height}?access_token={MAPBOX_TOKEN}"
    
    try:
        response = requests.get(request_url)
        if response.status_code == 200:
            return Image.open(BytesIO(response.content))
        else:
            print(f"❌ Image Error: {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Connection Error fetching image: {e}")
        return None

# --- MAIN LIST ---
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

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. Create a directory to store images
    current_dir = Path(__file__).parent
    output_dir = current_dir / "satellite_images_adapted"

    # 2. Loop through cities
    for i, city in enumerate(city_names):
        print(f"[{i+1}/{len(city_names)}] Processing {city}...", end=" ", flush=True)
        
        # Get location
        coords = get_coordinates(city)
        
        if coords:
            lat, lon = coords
            # Get Image
            image = get_satellite_image(lat, lon)
            
            if image:
                # Sanitize filename (replace spaces with underscores)
                safe_name = city.replace(" ", "_")
                file_path = output_dir / f"{safe_name}.png"
                
                image.save(file_path)
                print(f"✅ Saved.")
            else:
                print("Skipped (No Image).")
        else:
            print("Skipped (No Coords).")
            
        # Optional: Short pause to be polite to the API (though not strictly necessary)
        time.sleep(0.5)

    print("\n🎉 Done! All city images have been downloaded.")