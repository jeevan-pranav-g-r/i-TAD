import fitz  # PyMuPDF
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def pdf_to_png(pdf_path, dpi=300, output_name="map.png"):
    """
    Convert PDF to high-quality PNG using PyMuPDF.
    Saves the PNG in the current working directory for pipeline compatibility.
    Args:
        pdf_path: Path to the PDF file.
        dpi: Resolution for the output image.
        output_name: Name of the output PNG file.

    Returns:
        Path to the saved PNG file.
    """
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Could not open PDF: {e}")
        return None

    # Only process the first page
    page = doc[0]
    zoom_factor = dpi / 72.0
    matrix = fitz.Matrix(zoom_factor, zoom_factor)
    pix = page.get_pixmap(matrix=matrix, alpha=False)

    # Save PNG file to current working directory
    output_path = os.path.join(os.getcwd(), output_name)
    pix.save(output_path)
    print(f"Saved: {output_path} ({pix.width}x{pix.height} pixels)")
    doc.close()
    return output_path


def crop_largest_inner_rectangle(image_path, output_path, min_area=5000, show=False):
    """
    Find and crop the largest valid inner rectangle from an image.
    Args:
        image_path: Path to the input image
        output_path: Path to save the cropped rectangle
        min_area: Minimum area threshold for rectangles
        show: If True, display the cropped image
    Returns:
        True if a rectangle was found and cropped, else False
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not open image {image_path}")
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    height, width = image.shape[:2]
    max_area = 0.5 * height * width
    max_rect = None
    max_area_found = 0
    if hierarchy is not None:
        for i, cnt in enumerate(contours):
            approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                area = cv2.contourArea(approx)
                if min_area < area < max_area and hierarchy[0][i][3] != -1:
                    if area > max_area_found:
                        max_area_found = area
                        x, y, w, h = cv2.boundingRect(approx)
                        max_rect = (x, y, w, h)
    if max_rect:
        x, y, w, h = max_rect
        cropped = image[y:y+h, x:x+w]

        # Save cropped image also in current working directory to ensure pipeline access
        cv2.imwrite(output_path, cropped)
        print(f"Saved cropped image as {output_path}")
        if show:
            plt.imshow(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            plt.title("Cropped Rectangle")
            plt.axis('off')
            plt.show()
        return True
    else:
        print("No suitable rectangle found.")
        return False


if __name__ == "__main__":
    # Settings:
    PDF_PATH = os.path.join(os.getcwd(), "District map.pdf")  # ensure full path or place the PDF in current directory
    PNG_NAME = "map.png"
    CROPPED_NAME = "cropped_rectangle.png"
    DPI = 300

    # Step 1: Convert PDF to PNG (in current directory)
    png_path = pdf_to_png(PDF_PATH, dpi=DPI, output_name=PNG_NAME)
    if not png_path or not os.path.exists(png_path):
        print("Failed to convert PDF to PNG. Exiting.")
        exit(1)

    # Step 2: Detect and crop largest inner rectangle (save also in current directory)
    cropped_path = os.path.join(os.getcwd(), CROPPED_NAME)
    crop_success = crop_largest_inner_rectangle(png_path, cropped_path, min_area=5000, show=True)
    if not crop_success:
        print("Cropping failed or no rectangle found. Exiting.")
        exit(1)

    print("PDF cropping completed successfully.")
