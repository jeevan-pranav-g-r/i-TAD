import numpy as np
from pycpd.rigid_registration import RigidRegistration
from pycpd.deformable_registration import DeformableRegistration
import numpy as np
import joblib  # for saving multiple objects compactly

def save_cpd_transform(TY_nonrigid, height, width, Y, scaler_img, scaler_geo, filepath="cpd_transform.pkl"):
    data = {
        "height": height,
        "width": width,
        "TY_nonrigid": TY_nonrigid,
        "Y": Y,
        "scaler_img": scaler_img,
        "scaler_geo": scaler_geo,
    }
    joblib.dump(data, filepath)
    print(f"✅ CPD transformation saved to {filepath}")

def run_cpd(img_norm, geo_norm, beta=2.0, lam=3.0, max_iter=100, tol=1e-5):
    X = geo_norm.astype(np.float64)   # fixed (reference)
    Y = img_norm.astype(np.float64)   # moving (image boundary)

    # Rigid init
    rigid = RigidRegistration(X=X, Y=Y)
    TY_rigid, _ = rigid.register()

    # Non-rigid refinement
    nonrigid = DeformableRegistration(X=X, Y=TY_rigid, beta=beta,
        lam=lam, max_iterations=max_iter, tolerance=tol,
    )
    TY_nonrigid, _ = nonrigid.register()

    return X, Y, TY_nonrigid
    

def inverse_cpd_nn(NearestNeighbors, TY, Y_original, query_point):
    """
    Nearest neighbor inverse (good for boundary points).
    """
    nbrs = NearestNeighbors(n_neighbors=1).fit(TY)
    dist, idx = nbrs.kneighbors([query_point])
    return Y_original[idx[0][0]]
from scipy.interpolate import Rbf

def build_inverse_rbf(TY, Y_original):
    """
    Build smooth inverse mapping using RBF interpolation.
    Returns a function that maps from CPD space -> original image space.
    """
    rbf_x = Rbf(TY[:,0], TY[:,1], Y_original[:,0], function='thin_plate')
    rbf_y = Rbf(TY[:,0], TY[:,1], Y_original[:,1], function='thin_plate')

    def inverse_func(pt):
        x_t, y_t = pt
        return np.array([rbf_x(x_t, y_t), rbf_y(x_t, y_t)])

    return inverse_func

def transform(TY_nonrigid, Y, img_norm):
    rbf_x = Rbf(img_norm[:, 0], img_norm[:, 1], TY_nonrigid[:, 0], function='thin_plate')
    rbf_y = Rbf(img_norm[:, 0], img_norm[:, 1], TY_nonrigid[:, 1], function='thin_plate')
    inv_rbf = build_inverse_rbf(TY_nonrigid, Y)
    return inv_rbf, rbf_x, rbf_y

def get_pixels(query_pts, scaler_geo, inv_rbf, scaler_img, height):
    pixel_points = []
    for i in query_pts:
        query_pt = scaler_geo.transform([i[::-1]])[0]
        orig_rbf = inv_rbf(query_pt)
        pixel_point= scaler_img.inverse_transform([orig_rbf])[0]

        x, y_flipped = pixel_point
        y_orig = height - y_flipped
        pixel_points.append([x, y_orig])
    return np.array(pixel_points)

def get_latlong(query_pts, height, scaler_img, rbf_x, rbf_y, scaler_geo):
    lat_long_points = []
    for i in query_pts:
        x, y = i[0], height - i[1]
        x, y = scaler_img.transform([[x, y]])[0]

        x_geo_norm = rbf_x(x, y)
        y_geo_norm = rbf_y(x, y)
        geo_norm_pt = np.array([x_geo_norm, y_geo_norm])

        geo_latlong = scaler_geo.inverse_transform(geo_norm_pt.reshape(1,-1))[0]
        lat_long_points.append(geo_latlong)

    return np.array(lat_long_points)


