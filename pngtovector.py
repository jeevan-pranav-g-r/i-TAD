from PIL import Image
import numpy as np
import rasterio.features
import geopandas as gpd
from shapely.geometry import shape
from sqlalchemy import create_engine, text
import urllib.parse
from rasterio.transform import from_origin

# === Step 1: Load PNG image ===
png_path = "national_highway.png"  # Make sure this file exists
img = Image.open(png_path).convert("L")  # Convert to grayscale
img_np = np.array(img)

# === Step 2: Convert to binary mask ===
binary_mask = (img_np > 128).astype(np.uint8)
height, width = binary_mask.shape

# === Step 3: Define transform (origin at top-left, pixel size = 1) ===
transform = from_origin(0, height, 1, 1)

# === Step 4: Extract shapes from binary mask ===
shapes = list(rasterio.features.shapes(binary_mask, transform=transform))
geoms = [shape(geom) for geom, val in shapes if val == 1]

# === Step 5: Create GeoDataFrame ===
gdf = gpd.GeoDataFrame(geometry=geoms)
gdf["id"] = range(1, len(gdf) + 1)

# === Step 6: Set CRS properly ===
gdf.set_crs(epsg=4326, inplace=True)

# === Step 7: Connect to PostGIS ===
user = 'postgres'
password = urllib.parse.quote_plus('Trichy@2006')  # Safe for special chars
host = 'localhost'
port = '5433'
dbname = 'segmented_images'

db_url = f"postgresql://{user}:{password}@{host}:{port}/{dbname}"
engine = create_engine(db_url)

# === Step 8: Ensure PostGIS extension is enabled ===
with engine.connect() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))

# === Step 9: Upload to PostGIS ===
table_name = "national_highway_vectors"
gdf.to_postgis(
    name=table_name,
    con=engine,
    schema='public',
    if_exists='replace',
    index=False
)

print(f"✅ Vector data successfully stored in PostGIS table '{table_name}'")
