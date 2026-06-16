import cv2
import easyocr
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from scipy import stats
from collections import Counter

# Load image
image_path = "cropped_rectangle.png"
output_image_path = "annotated_image.png"
output_txt = "result.txt"
SCORE_THRESHOLD = 0.25

img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Image not found at {image_path}")
img_copy = img.copy()

# Initialize OCR reader
reader = easyocr.Reader(['en'], gpu=False)
results = reader.readtext(img)

# Convert to different color spaces for better analysis
def convert_color_spaces(img):
    """Convert image to multiple color spaces for robust analysis"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    return hsv, lab, yuv

# Improved edge detection with multiple techniques
def enhanced_edge_detection(img):
    """Apply multiple edge detection methods for better line detection"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Multiple edge detection methods
    canny = cv2.Canny(blurred, 50, 150)

    # Adaptive threshold for better edge detection
    adaptive_thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)

    # Combine edge maps
    combined_edges = cv2.bitwise_or(canny, cv2.bitwise_not(adaptive_thresh))

    return combined_edges

# Advanced line detection
def detect_lines_advanced(edges):
    """Enhanced line detection with better filtering"""
    # Standard Hough Line detection
    lines_standard = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                                   minLineLength=80, maxLineGap=15)

    # Probabilistic Hough Line detection with different parameters
    lines_prob = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60,
                               minLineLength=60, maxLineGap=20)

    line_segments = []
    all_lines = []

    if lines_standard is not None:
        all_lines.extend(lines_standard)
    if lines_prob is not None:
        all_lines.extend(lines_prob)

    for line in all_lines:
        x1, y1, x2, y2 = line[0]
        # Filter for horizontal lines with some tolerance
        if abs(y1 - y2) <= 5 and abs(x2 - x1) >= 50:
            line_segments.append(((x1, y1), (x2, y2)))

    return line_segments

# Method 1: K-means clustering for dominant color extraction
def extract_dominant_color_kmeans(img_region, k=3, exclude_white=True):
    """Extract dominant colors using K-means clustering"""
    if img_region.size == 0:
        return None, None

    # Reshape image to be a list of pixels
    pixels = img_region.reshape(-1, 3)

    # Filter out white/bright pixels if specified
    if exclude_white:
        # Remove pixels that are too bright (likely background)
        mask = np.max(pixels, axis=1) < 240
        # Remove pixels that are too uniform (likely white/gray)
        std_mask = np.std(pixels, axis=1) > 10
        combined_mask = mask & std_mask
        if np.sum(combined_mask) > 0:
            pixels = pixels[combined_mask]

    if len(pixels) < k:
        return None, None

    # Apply K-means clustering
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pixels)

    # Get the most frequent cluster (dominant color)
    labels = kmeans.labels_
    label_counts = Counter(labels)
    dominant_label = label_counts.most_common(1)[0][0]
    dominant_color = kmeans.cluster_centers_[dominant_label].astype(int)

    # Convert to hex
    b, g, r = dominant_color
    hex_code = '#{:02X}{:02X}{:02X}'.format(r, g, b)

    return tuple(dominant_color), hex_code

# Method 2: DBSCAN clustering for noise-robust color extraction
def extract_color_dbscan(img_region, eps=10, min_samples=5):
    """Extract colors using DBSCAN clustering for noise robustness"""
    if img_region.size == 0:
        return None, None

    pixels = img_region.reshape(-1, 3)

    # Filter bright pixels
    mask = np.max(pixels, axis=1) < 240
    if np.sum(mask) == 0:
        return None, None

    pixels = pixels[mask]

    if len(pixels) < min_samples * 2:
        return None, None

    # Apply DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(pixels)

    # Find the largest cluster (excluding noise points labeled as -1)
    unique_labels = np.unique(labels)
    if len(unique_labels) == 1 and unique_labels[0] == -1:
        return None, None

    cluster_sizes = [(label, np.sum(labels == label)) for label in unique_labels if label != -1]
    if not cluster_sizes:
        return None, None

    largest_cluster_label = max(cluster_sizes, key=lambda x: x[1])[0]
    cluster_pixels = pixels[labels == largest_cluster_label]

    # Get median color of the largest cluster
    median_color = np.median(cluster_pixels, axis=0).astype(int)
    b, g, r = median_color
    hex_code = '#{:02X}{:02X}{:02X}'.format(r, g, b)

    return tuple(median_color), hex_code

# Method 3: Statistical mode-based color extraction
def extract_color_statistical(img_region, bins=32):
    """Extract color using statistical analysis and histograms"""
    if img_region.size == 0:
        return None, None

    pixels = img_region.reshape(-1, 3)

    # Filter out bright pixels
    mask = np.max(pixels, axis=1) < 240
    if np.sum(mask) == 0:
        return None, None

    pixels = pixels[mask]

    # Convert to HSV for better color analysis
    pixels_hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)

    # Find the most frequent hue
    hue_hist = np.histogram(pixels_hsv[:, 0], bins=bins, range=(0, 180))[0]
    dominant_hue_bin = np.argmax(hue_hist)
    dominant_hue = (dominant_hue_bin * 180) // bins

    # Filter pixels with similar hue
    hue_tolerance = 180 // bins + 5
    hue_mask = np.abs(pixels_hsv[:, 0] - dominant_hue) <= hue_tolerance

    if np.sum(hue_mask) == 0:
        return None, None

    filtered_pixels = pixels[hue_mask]

    # Get median of filtered pixels
    median_color = np.median(filtered_pixels, axis=0).astype(int)
    b, g, r = median_color
    hex_code = '#{:02X}{:02X}{:02X}'.format(r, g, b)

    return tuple(median_color), hex_code

# Method 4: Multi-scale superpixel-based color extraction
def extract_color_superpixel(img, x1, y1, x2, y2, band=5):
    """Extract color using superpixel segmentation approach"""
    # Ensure proper ordering
    x1, x2 = sorted([x1, x2])
    y1, y2 = sorted([y1, y2])

    # Expand the region
    y1_band = max(0, y1 - band)
    y2_band = min(img.shape[0] - 1, y2 + band)
    x1_band = max(0, x1 - band)
    x2_band = min(img.shape[1] - 1, x2 + band)

    line_crop = img[y1_band:y2_band + 1, x1_band:x2_band + 1]

    if line_crop.size == 0:
        return None, None

    # Apply SLIC superpixel segmentation
    from skimage.segmentation import slic
    from skimage.measure import regionprops

    try:
        # Convert to RGB for skimage
        line_crop_rgb = cv2.cvtColor(line_crop, cv2.COLOR_BGR2RGB)
        segments = slic(line_crop_rgb, n_segments=10, compactness=10, sigma=1)

        # Find the segment with the most uniform color (likely the line)
        best_color = None
        best_hex = None
        min_variance = float('inf')

        for segment_id in np.unique(segments):
            mask = segments == segment_id
            segment_pixels = line_crop_rgb[mask]

            if len(segment_pixels) < 5:
                continue

            # Calculate color variance
            variance = np.sum(np.var(segment_pixels, axis=0))

            # Skip if too bright (likely background)
            mean_brightness = np.mean(segment_pixels)
            if mean_brightness > 200:
                continue

            if variance < min_variance:
                min_variance = variance
                median_color_rgb = np.median(segment_pixels, axis=0).astype(int)
                # Convert back to BGR
                best_color = (median_color_rgb[2], median_color_rgb[1], median_color_rgb[0])
                r, g, b = median_color_rgb
                best_hex = '#{:02X}{:02X}{:02X}'.format(r, g, b)

        return best_color, best_hex

    except ImportError:
        # Fallback to K-means if scikit-image is not available
        return extract_dominant_color_kmeans(line_crop)

# Enhanced line color extraction with multiple methods
def extract_line_color_advanced(img, x1, y1, x2, y2, band=4):
      """
      Extract line color using multiple advanced methods with perceptual color analysis
      and robust consensus for improved accuracy
      """
      # Ensure proper coordinate ordering
      x1, x2 = sorted([x1, x2])
      y1, y2 = sorted([y1, y2])

      # Determine orientation and extract region
      horizontal = abs(y2 - y1) <= abs(x2 - x1)

      if horizontal:
          y1_band = max(0, y1 - band)
          y2_band = min(img.shape[0] - 1, y2 + band)
          line_crop = img[y1_band:y2_band + 1, x1:x2 + 1]
      else:
          x1_band = max(0, x1 - band)
          x2_band = min(img.shape[1] - 1, x2 + band)
          line_crop = img[y1:y2 + 1, x1_band:x2_band + 1]

      if line_crop.size == 0:
          return None, None

      # Try multiple extraction methods
      methods = [
          ("K-means", lambda: extract_dominant_color_kmeans(line_crop)),
          ("DBSCAN", lambda: extract_color_dbscan(line_crop)),
          ("Statistical", lambda: extract_color_statistical(line_crop)),
          ("Superpixel", lambda: extract_color_superpixel(img, x1, y1, x2, y2, band))
      ]

      results = []
      for method_name, method_func in methods:
          try:
              color_bgr, hex_code = method_func()
              if color_bgr is not None:
                  results.append((method_name, color_bgr, hex_code))
          except Exception as e:
              print(f"Method {method_name} failed: {e}")
              continue

      if not results:
          return None, None

      # Single result case
      if len(results) == 1:
          return results[0][1], results[0][2]

      # Convert colors to perceptually uniform LAB space
      lab_colors = []
      for _, color_bgr, _ in results:
          bgr_pixel = np.uint8([[list(color_bgr)]])
          lab_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2LAB)
          lab_colors.append(lab_pixel[0, 0].tolist())

      # Calculate perceptual distances in LAB space
      color_distances = []
      for i, lab1 in enumerate(lab_colors):
          distances = []
          for j, lab2 in enumerate(lab_colors):
              if i != j:
                  # Perceptually accurate distance in LAB space
                  dist = np.sqrt(sum((a - b) ** 2 for a, b in zip(lab1, lab2)))
                  distances.append(dist)
          color_distances.append((i, np.mean(distances)))

      # Robust consensus with outlier rejection
      distances = [d for _, d in color_distances]
      mean_dist = np.mean(distances)
      std_dist = np.std(distances)

      # Filter outliers (beyond 1.5σ)
      valid_indices = [
          idx for idx, (_, d) in enumerate(color_distances)
          if d <= mean_dist + 1.5 * std_dist
      ]

      # Fallback to most consistent color if no valid results
      if not valid_indices:
          best_idx = min(color_distances, key=lambda x: x[1])[0]
          return results[best_idx][1], results[best_idx][2]

      # Weighted consensus based on perceptual consistency
      weights = [
          1 / (color_distances[i][1] + 1e-5)  # Avoid division by zero
          for i in valid_indices
      ]

      # Compute weighted average in LAB space
      avg_lab = np.average(
          [lab_colors[i] for i in valid_indices],
          axis=0,
          weights=weights
      )

      # Convert back to BGR
      avg_lab = np.uint8([[avg_lab]])
      avg_bgr = cv2.cvtColor(avg_lab, cv2.COLOR_LAB2BGR)[0, 0]
      color_bgr = tuple(map(int, avg_bgr))

      # Generate HEX code
      b, g, r = color_bgr
      hex_code = '#{:02X}{:02X}{:02X}'.format(r, g, b)

      return color_bgr, hex_code

# Enhanced edge detection and line detection
edges = enhanced_edge_detection(img)
line_segments = detect_lines_advanced(edges)

# Find line adjacent to text 
def find_adjacent_line_and_color(text_bbox, img, line_segments, y_tol=20, x_pad=10):
    (tl, tr, br, bl) = text_bbox
    tx_right = int(tr[0])
    ty_mid = int((tl[1] + bl[1]) / 2)

    for (lx1, ly1), (lx2, ly2) in line_segments:
        line_y = (ly1 + ly2) // 2
        line_x_min = min(lx1, lx2)

        if abs(line_y - ty_mid) <= y_tol and line_x_min > tx_right + x_pad:
            color_bgr, hex_color = extract_line_color_advanced(img, lx1, ly1, lx2, ly2)
            if color_bgr:
                return ((lx1, ly1), (lx2, ly2)), color_bgr, hex_color

    return None, None, None

# Group text boxes function 
def group_text_boxes(results, y_thresh=15, x_thresh=50):
    grouped = []
    used = set()
    for i, (bbox1, text1, score1) in enumerate(results):
        if i in used or score1 < SCORE_THRESHOLD:
            continue
        box_group = [(bbox1, text1.strip(), score1)]
        used.add(i)

        all_points = [pt for pt in bbox1]

        for j, (bbox2, text2, score2) in enumerate(results):
            if j in used or score2 < SCORE_THRESHOLD:
                continue
            y_diff = abs(bbox1[0][1] - bbox2[0][1])
            x_gap = bbox2[0][0] - bbox1[1][0]

            if y_diff <= y_thresh and 0 < x_gap < x_thresh:
                box_group.append((bbox2, text2.strip(), score2))
                used.add(j)
                all_points.extend([pt for pt in bbox2])

        all_points = np.array(all_points)
        min_x, min_y = np.min(all_points, axis=0)
        max_x, max_y = np.max(all_points, axis=0)
        merged_bbox = np.array([
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ])

        combined_text = ' '.join(t[1] for t in box_group).upper()
        grouped.append((merged_bbox, combined_text))
    return grouped

# Process and annotate with improved color detection
grouped_results = group_text_boxes(results)
final_labels = []

print("Processing labels with advanced color detection...")
for bbox, text in grouped_results:
    matched_line, color_bgr, hex_color = find_adjacent_line_and_color(bbox, img, line_segments)
    if matched_line:
        r, g, b = color_bgr[2], color_bgr[1], color_bgr[0]
        final_labels.append({'label': text, 'bgr': color_bgr, 'rgb': (r, g, b), 'hex': hex_color})
        print(f"Detected: {text} -> {color_bgr} ({hex_color})")

        # Draw annotations
        cv2.rectangle(img_copy,
                      (int(bbox[0][0]), int(bbox[0][1])),
                      (int(bbox[2][0]), int(bbox[2][1])),
                      (0, 255, 0), 2)
        cv2.putText(img_copy, text, (int(bbox[0][0]), int(bbox[0][1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.line(img_copy, matched_line[0], matched_line[1], (0, 0, 255), 2)

# Save results
cv2.imwrite(output_image_path, img_copy)

# Display result
plt.figure(figsize=(12, 16))
plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
plt.title("Enhanced Color Detection Results")
plt.axis("off")
plt.show()

# Output results
print("\nENHANCED COLOR DETECTION RESULTS")
print("Detected Labels and Their Line Colors (BGR and HEX):")
for item in final_labels:
    print(f"- {item['label']}: RGB = {item['rgb']}, HEX = {item['hex']}")

# Save to file
with open(output_txt, 'w') as f:
    f.write("Enhanced Color Detection Results:\n")
    for item in final_labels:
        f.write(f"- {item['label']}: RGB = {item['rgb']}, HEX = {item['hex']}\n")

print(f"\nResults saved to: {output_txt}")
print(f"Annotated image saved to: {output_image_path}")
