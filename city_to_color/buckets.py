import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import os
import zipfile
import io
from pathlib import Path

# --- CORE ALGORITHM: CATEGORICAL EXTRACTION ---
def extract_category_palette(img_bytes):
    """
    Extracts exactly 5 colors based on semantic categories:
    Warm, Cool, Vegetation, Bright, Neutral.
    Returns:
        final_palette (numpy array): 5x3 array of RGB colors
        fig (matplotlib figure): The visual plot
        category_names (list): The names of the categories for mapping
    """
    # 1. Decode Image
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return None, None, None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 2. Downsample & Blur
    h, w = img_rgb.shape[:2]
    scale = 400 / max(h, w)
    img_small = cv2.resize(img_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    img_blur = cv2.GaussianBlur(img_small, (5, 5), 0)

    # 3. Convert to HSV
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_RGB2HSV)

    # 4. Define Categories
    categories = {
        "Warm": [
            (np.array([0, 50, 50]), np.array([25, 255, 255])),    # Red/Orange
            (np.array([160, 50, 50]), np.array([180, 255, 255]))  # Pink/Red
        ],
        "Cool": [
            (np.array([90, 30, 40]), np.array([130, 255, 255]))   # Blue/Cyan
        ],
        "Nature": [
            (np.array([35, 30, 40]), np.array([85, 255, 255]))    # Green
        ],
        "Bright": [
            (np.array([0, 0, 200]), np.array([180, 60, 255]))     # High Value
        ],
        "Neutral": [
            (np.array([0, 0, 0]), np.array([180, 255, 100])),     # Dark/Black
            (np.array([0, 0, 40]), np.array([180, 40, 180]))      # Gray
        ]
    }

    palette_colors = []
    category_names = []

    # Global Fallback
    global_pixels = img_small.reshape(-1, 3)
    kmeans_global = KMeans(n_clusters=1, n_init="auto", random_state=42)
    kmeans_global.fit(global_pixels)
    fallback_color = kmeans_global.cluster_centers_[0].astype(int)

    # 5. Extract Colors
    for name, ranges in categories.items():
        category_names.append(name)

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

        pixels = img_small[mask > 0]

        if len(pixels) > 50:
            kmeans = KMeans(n_clusters=1, n_init="auto", random_state=42)
            kmeans.fit(pixels)
            color = kmeans.cluster_centers_[0].astype(int)
            palette_colors.append(color)
        else:
            palette_colors.append(fallback_color)

    final_palette = np.array(palette_colors, dtype=np.uint8)

    # 6. Generate Plot
    fig = plt.figure(figsize=(10, 2))
    for i, c in enumerate(final_palette):
        plt.subplot(1, 5, i+1)
        swatch = np.zeros((100, 100, 3), dtype=np.uint8)
        swatch[:] = c
        plt.imshow(swatch)
        plt.axis("off")

        hex_code = '#{:02x}{:02x}{:02x}'.format(*c)
        plt.title(f"{category_names[i]}\n{hex_code}", fontsize=8, y=-0.3)

    plt.tight_layout()
    plt.close()

    return final_palette, fig, category_names

# --- BATCH PROCESSOR ---
def process_zip_batch(input_zip_path, output_zip_path):
    print(f"Processing Batch with Hex Output: {input_zip_path}")

    processed_count = 0

    with zipfile.ZipFile(input_zip_path, 'r') as z_in, \
         zipfile.ZipFile(output_zip_path, 'w', zipfile.ZIP_DEFLATED) as z_out:

        file_list = [f for f in z_in.namelist() if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        total_files = len(file_list)

        for file_name in file_list:
            try:
                img_data = z_in.read(file_name)

                # Run Algorithm
                palette, fig, cat_names = extract_category_palette(img_data)

                if fig is not None:
                    base_name = os.path.splitext(os.path.basename(file_name))[0]

                    # 1. Save Image
                    img_buffer = io.BytesIO()
                    fig.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                    z_out.writestr(f"{base_name}_categorical.png", img_buffer.getvalue())

                    # 2. Save Text File (Hex Codes)
                    # Create formatted string
                    text_content = f"Palette for {base_name}\n"
                    text_content += "=" * 30 + "\n"

                    for i, color in enumerate(palette):
                        hex_code = '#{:02x}{:02x}{:02x}'.format(*color)
                        category = cat_names[i]
                        # Format: Category: #HEX (R, G, B)
                        text_content += f"{category:<10}: {hex_code}  (RGB: {color[0]}, {color[1]}, {color[2]})\n"

                    z_out.writestr(f"{base_name}_categorical.txt", text_content)

                    processed_count += 1
                    print(f"[{processed_count}/{total_files}] Processed: {base_name}")
                else:
                    print(f"Skipped (Unreadable): {file_name}")

            except Exception as e:
                print(f"Error processing {file_name}: {e}")

    print(f"\nDone! Saved {processed_count} palettes and text files to: {output_zip_path}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Update paths
    current_dir = Path(__file__).parent
    INPUT_ZIP = current_dir / "satellite_images.zip"
    OUTPUT_ZIP = current_dir / "palettes_categorical.zip"

    if os.path.exists(INPUT_ZIP):
        process_zip_batch(INPUT_ZIP, OUTPUT_ZIP)
    else:
        print(f"Input zip file not found: {INPUT_ZIP}")
