import pygame
import cv2
import numpy as np
import time
import requests

# -----------------------------
# CONFIGURATION
# -----------------------------
ip = "10.243.135.90"  # your device IP
image_path = r"D:\itad_final\textures\t.jpeg"
threshold_value = 128   # pixel brightness cutoff
freq = 50               # frequency constant
duty_bright = 50        # duty when pixel is bright
duty_dark = 100         # duty when pixel is dark

# -----------------------------
# LOAD IMAGE
# -----------------------------
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise Exception("Image failed to load. Check filename and path.")

# -----------------------------
# INIT PYGAME DISPLAY
# -----------------------------
pygame.init()
info = pygame.display.Info()
screen_w, screen_h = info.current_w, info.current_h

# Resize image to fit screen
img_resized = cv2.resize(img, (screen_w, screen_h), interpolation=cv2.INTER_NEAREST)
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
img_surface = pygame.surfarray.make_surface(np.transpose(img_rgb, (1, 0, 2)))

# Fullscreen window
window = pygame.display.set_mode((screen_w, screen_h), pygame.FULLSCREEN)
pygame.display.set_caption("River Boundary")

clock = pygame.time.Clock()
running = True
last_state = None  # to avoid redundant requests

# -----------------------------
# MAIN LOOP
# -----------------------------
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (
            event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

    # Draw the image fullscreen
    window.blit(img_surface, (0, 0))
    pygame.display.flip()

    # Get mouse position and pixel value
    mx, my = pygame.mouse.get_pos()
    if 0 <= mx < screen_w and 0 <= my < screen_h:
        pixel_value = img_resized[my, mx]
        state = pixel_value > threshold_value  # bright or dark region

         # only send if state changes
        if state != last_state:
            try:
                if state:
                    requests.get(f"http://{ip}/set?freq={freq}&duty={duty_bright}", timeout=1)
                    print(f"Bright pixel → Duty {duty_bright}")
                else:
                    requests.get(f"http://{ip}/set?freq={freq}&duty={duty_dark}", timeout=1)
                    print(f"Dark pixel → Duty {duty_dark}")
                last_state = state
            except requests.RequestException:
                print("⚠️  Connection to device failed.")

    # Limit loop speed for smoother frame and less CPU use
    clock.tick(60)

# -----------------------------
# CLEAN EXIT
# -----------------------------
pygame.quit()
print("Exited cleanly.")
