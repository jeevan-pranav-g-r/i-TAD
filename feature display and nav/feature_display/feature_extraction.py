import cv2
import numpy as np
import re
import os
from scipy.ndimage import binary_fill_holes

# STEP 1: Color legend enhancement
updated_colors = {
    "FOREST BOUNDARY": (114, 212, 37),
    "RIVER BOUNDARY": (98, 246, 255)
}
updated_hex = {k: '#{:02X}{:02X}{:02X}'.format(*v) for k, v in updated_colors.items()}

input_path = "result.txt"
output_path = "result1.txt"

print("Updating color legend file...")

with open(input_path, "r") as infile:
    lines = infile.readlines()

output_lines = []
for line in lines:
    line = re.sub(r'police\s*sation', 'POLICE STATION', line, flags=re.IGNORECASE)
    if "PHC" in line or "ASSEMBLY NAME" in line:
        continue
    for label in updated_colors:
        if label in line:
            rgb = updated_colors[label]
            hex_val = updated_hex[label]
            line = f"- {label}: RGB = {rgb}, HEX = {hex_val}\n"
            break
    output_lines.append(line)

with open(output_path, "w") as outfile:
    outfile.writelines(output_lines)

print(f"Updated legend saved to: {output_path}\n")

def parse_color_file(txt_path):
    """Extract {feature_name: (B, G, R)} from legend file."""
    pattern = re.compile(r"-\s*(.*?)\s*:\s*RGB\s*=\s*\((\d+),\s*(\d+),\s*(\d+)\)", re.I)
    colors = {}
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line.strip())
            if m:
                name, r, g, b = m.group(1).strip(), int(m[2]), int(m[3]), int(m[4])
                colors[name] = (b, g, r)  # Convert RGB to BGR for OpenCV
    return colors


def remove_feature_from_image(img, mask, bg=(255, 255, 255)):
    """Remove masked region from the image to avoid re-detection."""
    out = img.copy()
    for c in range(3):
        out[:, :, c][mask > 0] = bg[c]
    return out


def close_and_fill_contours(mask):
    """Close gaps and fill feature contours to create solid masks."""
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled, contours


def baseline_postprocess(mask, min_area=50):
    """Lightweight cleaning of binary mask using area thresholding and closing."""
    _, bin_ = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_, 8)
    keep = np.zeros_like(bin_)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8), 2)
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    keep = binary_fill_holes(keep.astype(bool)).astype(np.uint8) * 255
    return keep


def enhanced_postprocess(mask):
    """Stronger noise removal and contour restoration."""
    clean = baseline_postprocess(mask, min_area=100)
    dil = cv2.dilate(clean, np.ones((3, 3), np.uint8), 2)
    closed = cv2.morphologyEx(dil, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, cv2.FILLED)
    filled = binary_fill_holes(filled.astype(bool)).astype(np.uint8) * 255
    return filled


def remove_circles_from_mask(mask):
    """Detect and remove circular symbols from state highway layers."""
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    circles = cv2.HoughCircles(binary, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                               param1=50, param2=15, minRadius=8, maxRadius=70)
    clean_mask = binary.copy()
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            cv2.circle(clean_mask, (x, y), r + 2, 0, -1)
    return clean_mask


def extract_features(image_path, color_dict, tol=15, bg=(255, 255, 255)):
    """Main feature extraction pipeline."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    working = img.copy()
    out = {}
    for feat, bgr in color_dict.items():
        print(f"Processing feature: {feat}")
        lower = np.array([max(0, c - tol) for c in bgr])
        upper = np.array([min(255, c + tol) for c in bgr])
        raw = cv2.inRange(working, lower, upper)
        kernel = np.ones((3, 3), np.uint8) if any(k in feat.lower() for k in ["river", "boundary"]) else np.ones((5, 5), np.uint8)
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
        solid, _ = close_and_fill_contours(raw)
        working = remove_feature_from_image(working, solid, bg)
        if "state highway" in feat.lower():
            mask_final = solid
            proc_flag = "None"
        else:
            mask_final = enhanced_postprocess(solid)
            proc_flag = "Enhanced"
        out[feat] = {
            "bgr": bgr,
            "mask": mask_final,
            "pixel_count": int(np.sum(mask_final > 0)),
            "processing": proc_flag
        }
    return out, img


def post_process_state_highway(features_dict, feature_name="STATE_HIGHWAY"):
    """Apply circle cleaning to state highway layer."""
    for name, data in features_dict.items():
        if "state highway" in name.lower() or feature_name.lower() in name.lower():
            print(f"Post-processing: Removing circles in '{name}'")
            cleaned_mask = remove_circles_from_mask(data["mask"])
            data["mask"] = cleaned_mask
            data["pixel_count"] = int(np.sum(cleaned_mask > 0))
            data["processing"] = "Circle_Removal"
            print(f"Updated pixel count: {data['pixel_count']}")
    return features_dict


def clean_feature_filename(name):
    # Replace non-alphanumeric characters with space
    safe = re.sub(r"[^\w]", " ", name)
    # Normalize spaces
    safe = " ".join(safe.split()).lower()  # e.g., "district boundary"
    return safe

def remove_small_noise(mask, min_area=100):
	"""Remove small connected components (noise) below min_area."""
	_, bin_ = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
	num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_, 8)
	keep = np.zeros_like(bin_)
	for i in range(1, num):
		if stats[i, cv2.CC_STAT_AREA] >= min_area:
			keep[labels == i] = 255
	return keep

def thicken_and_close_gaps(mask, dilate_iter=3, close_kernel_size=9, min_area=50):
	"""Thicken lines, close gaps, and remove small noise."""
	# Remove small noise first
	cleaned = remove_small_noise(mask, min_area=min_area)
	# Create morphological kernel for closing
	kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
	# Dilation to thicken features
	dilated = cv2.dilate(cleaned, np.ones((7, 7), np.uint8), iterations=dilate_iter)
	# Morphological closing to close gaps
	closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel_close)
	return closed


def post_process_thicken_close(features_dict):
	targets_thicken = ["district boundary", "national highway", "state highway", "river boundary", "police station"]
	for name, data in features_dict.items():
		if any(t in name.lower() for t in targets_thicken):
			print(f"Thickening and closing gaps for feature: {name}")
			if "national highway" in name.lower():
				min_area_value = 300
			else:
				min_area_value = 50
			thickened_mask = thicken_and_close_gaps(data["mask"], dilate_iter=5, close_kernel_size=5, min_area=min_area_value)
			data["mask"] = thickened_mask
			data["pixel_count"] = int(np.sum(thickened_mask > 0))
			data["processing"] += "+ThickenClose"
	return features_dict



def save_masks(features, out_dir="extracted_features"):
    """Save each binary mask as a PNG image using clean feature names as filenames."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, d in features.items():
        clean_name = clean_feature_filename(name)
        path = os.path.join(out_dir, f"{clean_name}.png")
        cv2.imwrite(path, d["mask"])
        paths.append(path)
    print(f"Saved {len(paths)} masks to: {out_dir}")
    return paths

def write_report(features, out_dir):
    """Write CSV report of feature pixel counts and post-processing steps."""
    csv_path = os.path.join(out_dir, "summary_report.csv")
    with open(csv_path, "w") as f:
        f.write("Feature,Pixel_Count,Processing_Type\n")
        for n, d in features.items():
            f.write(f"{n},{d['pixel_count']},{d['processing']}\n")
    print(f"Summary report written to: {csv_path}")
    return csv_path


if __name__ == "__main__":
    color_file = "result1.txt"
    image_file = "map.png"
    out_folder = "extracted_features"

    print("Step 1: Parsing color legend...")
    colors = parse_color_file(color_file)
    print(f"Found {len(colors)} features in legend.")

    print("\nStep 2: Extracting features from map...")
    feats, _ = extract_features(image_file, colors)

    print("\nStep 3.1: Post-processing state highways...")
    feats = post_process_state_highway(feats)
    
    print("\nStep 3.2: Thickening and closing gaps for selected features...")
    feats = post_process_thicken_close(feats)


    print("\nStep 4: Saving masks...")
    save_masks(feats, out_folder)

    print("\nStep 5: Writing summary report...")
    report = write_report(feats, out_folder)

    print(f"Masks saved in   : {out_folder}")
    print(f"Summary CSV path : {report}")
