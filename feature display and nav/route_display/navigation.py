from scipy.interpolate import Rbf
from georef import load_ref_file, load_img_file, resample_img
import cv2
from pycpd_transform import run_cpd, build_inverse_rbf
from pycpd_transform import get_pixels, get_latlong, save_cpd_transform
from geopy.geocoders import Nominatim
import nav
import matplotlib
matplotlib.use('Agg') # <-- **** ADD THIS LINE **** Force non-GUI backend for threading
import matplotlib.pyplot as plt
import numpy as np
import joblib
import os
import pygame  # <-- NEW IMPORT
import io

# --- All your other files (georef.py, nav.py, pycpd_transform.py) stay the same ---
def load_cpd_transform(filepath="cpd_transform.pkl"):
    data = joblib.load(filepath)
    TY_nonrigid = data["TY_nonrigid"]
    Y = data["Y"]
    scaler_img = data["scaler_img"]
    scaler_geo = data["scaler_geo"]
    height, width = data["height"], data["width"]
    # rebuild RBFs
    rbf_x = Rbf(Y[:,0], Y[:,1], TY_nonrigid[:,0], function='thin_plate')
    rbf_y = Rbf(Y[:,0], Y[:,1], TY_nonrigid[:,1], function='thin_plate')
    inv_rbf = build_inverse_rbf(TY_nonrigid, Y)

    print(f"✅ CPD transformation reloaded from {filepath}")
    return TY_nonrigid, height, width,  Y, inv_rbf, rbf_x, rbf_y, scaler_img, scaler_geo

# Wrap all your code in this function
def find_route(start_location, end_location, constraints_list=[]):
	"""
	Main navigation pipeline.
	MODIFIED: Returns a Pygame Surface of the route. Uses 'Agg' backend.
	"""
	print(f"Attempting to find route from '{start_location}' to '{end_location}'")
	print(f"With constraints: {constraints_list}")

	# --- 1. Parse Constraints ---
	accept_toll = True
	if any("no toll" in c.lower() for c in constraints_list) or \
	   any("avoid toll" in c.lower() for c in constraints_list):
		print("Constraint found: Avoiding tolls.")
		accept_toll = False

	# --- 2. Setup ---
	if os.path.exists("cpd_transform.pkl"):
		TY_nonrigid, height, width,  Y, inv_rbf, rbf_x, rbf_y, scaler_img, scaler_geo = load_cpd_transform()
	else:
		kml_ref = r"nav\tamil-nadu.kml"
		tst_img = r"nav\rdnet.png"

		coords = load_ref_file(kml_ref)
		img_flipped, geo_pts, height, width, img = load_img_file(coords, tst_img, 60)
		img_norm, geo_norm, scaler_img, scaler_geo = resample_img(img_flipped, geo_pts)
		X, Y, TY_nonrigid = run_cpd(img_norm, geo_norm)
		inv_rbf = build_inverse_rbf(TY_nonrigid, Y)
		rbf_x = Rbf(img_norm[:,0], img_norm[:,1], TY_nonrigid[:,0], function='thin_plate')
		rbf_y = Rbf(img_norm[:,0], img_norm[:,1], TY_nonrigid[:,1], function='thin_plate')

		save_cpd_transform(TY_nonrigid, height, width, Y, scaler_img, scaler_geo)

	image1, image2, image3 = r'nav\sta.png', r'nav\nat.png', r'nav\dis.png'

	# --- 3. Geocoding ---
	geolocator = Nominatim(user_agent="geoapi_exa")

	try:
		location = geolocator.geocode(start_location)
		s_lat, s_lon = location.raw['lat'], location.raw['lon']
		location = geolocator.geocode(end_location)
		e_lat, e_lon = location.raw['lat'], location.raw['lon']
		print(f"Geocoded {start_location} -> ({s_lat}, {s_lon})")
		print(f"Geocoded {end_location} -> ({e_lat}, {e_lon})")
	except Exception as e:
		print(f"Error geocoding '{start_location}' or '{end_location}': {e}")
		return None # <-- Return nothing on failure

	# --- 4. Pixel Mapping ---
	tolls = [(11.3969455, 78.9934688), (11.3967172, 78.993598)]
	tolls_px = get_pixels(tolls, scaler_geo, inv_rbf, scaler_img, height)
	s_px, e_px = get_pixels([(s_lat, s_lon), (e_lat, e_lon)],
							 scaler_geo, inv_rbf, scaler_img, height)

	combined_mask = nav.read_image(image1, image2, image3, (width, height))
	G = nav.create_graph(combined_mask)
	start, end, *G_tolls = nav.find_nearest_node(G, [s_px, e_px, *tolls_px])

	print(f"Configuring graph for accept_toll={accept_toll}")
	G = nav.configure_toll(G, G_tolls, accept_toll)

	# --- 5. Calculate Path ---
	path = nav.optimal_route(G, start, end, astar = True)
	if not path: # Check if path finding failed
	    print("Error: Could not find a valid path between start and end nodes.")
	    return None
	print("Path length:", len(path))


	# --- 6. Plotting to a buffer ---
	path_mask_astar = np.zeros_like(combined_mask)
	for y, x in path: path_mask_astar[y, x] = 255
	thick_mask = cv2.dilate(combined_mask.astype(np.uint8), np.ones((3,3), np.uint8), iterations=1)
	G_tolls = np.array(G_tolls)

	fig, ax = plt.subplots(1, 1, figsize=(10, 8)) # This is safe now due to 'Agg'

	ax.imshow(thick_mask*255, cmap='gray')
	ys, xs = np.where(path_mask_astar)
	ax.scatter(xs, ys, c='white', s=10, label='Path')
	ax.scatter(start[1], start[0], c='blue', s=50, label='Start')
	ax.scatter(end[1], end[0], c='red', s=50, label='End')
	ax.scatter(G_tolls[:, 1], G_tolls[:, 0], c='yellow', s=50, label='Tolls')
	ax.set_title("A* Path")
	ax.axis('off')
	ax.legend()
	plt.tight_layout()

	# --- 7. Convert Matplotlib plot to Pygame Surface ---
	buf = io.BytesIO()
	# --- **** MODIFIED THIS LINE **** ---
	fig.savefig(buf, format="png") # Save as PNG, not rgba
	buf.seek(0)
	# --- Wrap Pygame load in try-except ---
	plot_surface = None
	try:
	    plot_surface = pygame.image.load(buf, "png").convert_alpha() # Load as PNG
	except pygame.error as e:
	    print(f"Error loading image buffer into Pygame: {e}")

	plt.close(fig) # Close the Matplotlib figure

	if plot_surface:
	    print("Returning route surface.")
	else:
	     print("Failed to create route surface.")
	return plot_surface # <-- RETURN THE IMAGE (or None if failed)

# You can add this block to test the file directly
if __name__ == "__main__":
    print("Testing navigation.py directly...")

    # --- NEW: Initialize Pygame display for testing ---
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.NOFRAME) # Create a tiny, hidden window
    # --- END NEW ---

    # Call find_route
    result_surface = find_route(
        start_location="pimbalur",
        end_location="padalur",
        constraints_list=["no tolls"]
    )

    # --- NEW: Check result and Quit Pygame ---
    if result_surface:
        print("✅ Test successful: Route surface created.")
        # You could optionally save the image here for visual inspection:
        # pygame.image.save(result_surface, "test_route_output.png")
        # print("Saved test output to test_route_output.png")
    else:
        print("❌ Test failed: Route surface was not created.")

    pygame.quit() # Clean up Pygame
    # --- END NEW ---
