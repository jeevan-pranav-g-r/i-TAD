from sklearn.preprocessing import MinMaxScaler
import numpy as np
import cv2
import geopandas as gpd

def load_ref_file(file_name):
    # Load the KML file
    kml_path = file_name #"tamil-nadu.kml"
    gdf = gpd.read_file(kml_path, driver="KML")

    district_name = "PERAMBALUR"
    district = gdf[gdf["Name"] == district_name]

    geom = district.geometry.iloc[0]

    if geom.geom_type == 'MultiPolygon':
        coords = list(geom.geoms[0].exterior.coords)
    else:
        coords = list(geom.exterior.coords)
    
    return coords

def load_img_file(coords, file_name, scale_percent = 50):
    img = cv2.imread(file_name)
    if scale_percent > 10:
        width = int(img.shape[1] * scale_percent / 100)
        height = int(img.shape[0] * scale_percent / 100)
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mask = gray < 250
    mask = mask.astype(np.uint8) * 255
    kernel = np.ones((3,3), np.uint8)
    mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea)

    img_points = largest_contour[:,0,:]   # Nx2 array of (x, y) points

    img_pts = np.array(img_points, dtype=np.float32)
    geo_pts = np.array(coords, dtype=np.float32)

    # Flip the y-axis of the image boundary
    height = img.shape[0]   # image height
    width = img.shape[1]
    img_flipped = img_pts.copy()
    img_flipped[:,1] = height - img_flipped[:,1]

    return img_flipped, geo_pts, height, width, img

def resample_boundary(np, boundary, n_points=1000):
    # Compute cumulative distance
    dists = np.sqrt(np.sum(np.diff(boundary, axis=0)**2, axis=1))
    cumdist = np.insert(np.cumsum(dists), 0, 0)
    total_len = cumdist[-1]
    target = np.linspace(0, total_len, n_points)
    resampled = np.zeros((n_points, 2))
    for i in range(2):
        resampled[:, i] = np.interp(target, cumdist, boundary[:, i])
    return resampled

def resample_img(img_flipped, geo_pts):
    img_resampled = resample_boundary(np, img_flipped, 1000)
    geo_resampled = resample_boundary(np, geo_pts, 1000)

    scaler_img = MinMaxScaler()
    scaler_geo = MinMaxScaler()

    img_norm = scaler_img.fit_transform(img_resampled)
    geo_norm = scaler_geo.fit_transform(geo_resampled)

    return img_norm, geo_norm, scaler_img, scaler_geo

