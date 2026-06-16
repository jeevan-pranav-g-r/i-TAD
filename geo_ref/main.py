##################################################################
##### GEOREFERENCING PIPELINE 
##### Inputs: KML reference, Test image
##################################################################

from scipy.interpolate import Rbf
from georef import load_ref_file, load_img_file, resample_img
import cv2
from pycpd_transform import run_cpd, build_inverse_rbf
from pycpd_transform import get_pixels, get_latlong
from geopy.geocoders import Nominatim
import nav
import matplotlib.pyplot as plt
import numpy as np

kml_ref = "./tamil-nadu.kml"
tst_img = "img/rdnet.png"
start_village = "perambalur"
end_village = "veppanthattai"
image1, image2, image3 = 'img/sta.png', 'img/nat.png', 'img/dis.png'


coords = load_ref_file(kml_ref)
img_flipped, geo_pts, height, width, img = load_img_file(coords, tst_img, 0)
img_norm, geo_norm, scaler_img, scaler_geo = resample_img(img_flipped, geo_pts)
X, Y, TY_nonrigid = run_cpd(img_norm, geo_norm)
inv_rbf = build_inverse_rbf(Rbf, TY_nonrigid, Y)
rbf_x = Rbf(img_norm[:,0], img_norm[:,1], TY_nonrigid[:,0], function='thin_plate')
rbf_y = Rbf(img_norm[:,0], img_norm[:,1], TY_nonrigid[:,1], function='thin_plate')


geolocator = Nominatim(user_agent="geoapi_example")

location = geolocator.geocode(start_village)
s_lat, s_lon = location.raw['lat'], location.raw['lon']

location = geolocator.geocode(end_village)
e_lat, e_lon = location.raw['lat'], location.raw['lon']


tolls = [(11.39565936774455, 78.99612132146908),]

tolls_px = get_pixels(tolls, scaler_geo, inv_rbf, scaler_img, height)
#tolls_px = [(3457, 1053)]

s_px, e_px = get_pixels([(s_lat, s_lon), (e_lat, e_lon)], 
                        scaler_geo, inv_rbf, scaler_img, height)



combined_mask = nav.read_image(image1, image2, image3, (width, height))
G = nav.create_graph(combined_mask)

start, end, *G_tolls = nav.find_nearest_node(G, [s_px, e_px, *tolls_px])

accept_toll = False
G = nav.configure_toll(G, G_tolls, accept_toll)

path1 = nav.optimal_route(G, start, end)

accept_toll = False
G2 = nav.configure_toll(G.copy(), G_tolls, accept_toll, remove = True)

path2 = nav.optimal_route(G2, start, end, astar = True)


print("Path length:", len(path1))
print("Start:", path1[0], "End:", path1[-1])

print("Path length:", len(path2))
print("Start:", path2[0], "End:", path2[-1])


path_mask_dijkstra = np.zeros_like(combined_mask)
for y, x in path1: path_mask_dijkstra[y, x] = 255

path_mask_astar = np.zeros_like(combined_mask)
for y, x in path2: path_mask_astar[y, x] = 255


thick_mask = cv2.dilate(combined_mask.astype(np.uint8), np.ones((3,3), np.uint8), iterations=1)

G_tolls = np.array(G_tolls)
fig, axs = plt.subplots(1, 2, figsize=(16, 8))
axs[0].imshow(thick_mask*255, cmap='gray')
ys, xs = np.where(path_mask_dijkstra)
axs[0].scatter(xs, ys, c='cyan', s=10, label='Path')
axs[0].scatter(start[1], start[0], c='blue', s=50, label='Start')
axs[0].scatter(end[1], end[0], c='red', s=50, label='End')

axs[0].scatter(G_tolls[:, 1], G_tolls[:, 0], c='yellow', s=50, label='Start')

axs[0].set_title("Shortest Path using Dijkstra")
axs[0].axis('off')
axs[0].legend()

axs[1].imshow(thick_mask*255, cmap='gray')
ys, xs = np.where(path_mask_astar)
axs[1].scatter(xs, ys, c='magenta', s=10, label='Path')
axs[1].scatter(start[1], start[0], c='blue', s=50, label='Start')
axs[1].scatter(end[1], end[0], c='red', s=50, label='End')
axs[1].set_title("Shortest Path using A*")
axs[1].axis('off')
axs[1].legend()

plt.tight_layout()
plt.show()
