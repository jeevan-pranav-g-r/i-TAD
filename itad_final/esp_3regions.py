import pygame
import requests

# -----------------------------
# CONFIGURATION
# -----------------------------
ip = "10.243.135.90"
fixed_duty = 50
last_freq = None

# -----------------------------
# INIT PYGAME & FONTS
# -----------------------------
pygame.init()
pygame.font.init()

# Use desktop resolution for fullscreen
info = pygame.display.Info()
screen_w, screen_h = info.current_w, info.current_h
window = pygame.display.set_mode((screen_w, screen_h), pygame.FULLSCREEN)
pygame.display.set_caption("Frequency Zones")

# Define Font (System default, size 80, Bold)
font = pygame.font.SysFont("Arial", 80, bold=True)

clock = pygame.time.Clock()
running = True

# -----------------------------
# MAIN LOOP
# -----------------------------
while running:
    # 1. Handle Events
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (
            event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

    # 2. Logic: Determine Frequency based on Mouse X-coordinate
    mx, my = pygame.mouse.get_pos()
    
    # Dividing screen width into 3 equal parts
    if mx < screen_w // 3:
        current_freq = 50
    elif mx < (2 * screen_w) // 3:
        current_freq = 10
    else:
        current_freq = 100

    # 3. Communication: Only send web request if region changes
    if current_freq != last_freq:
        try:
            url = f"http://{ip}/set?freq={current_freq}&duty={fixed_duty}"
            requests.get(url, timeout=1) 
            print(f"Region Change → Freq: {current_freq}Hz")
            last_freq = current_freq
        except requests.RequestException:
            print("⚠️ Device connection failed.")

    # 4. Drawing
    window.fill((0, 0, 0)) # Fill background black
    
    # --- Create Text Surfaces ---
    label1 = font.render("50 Hz", True, (255, 255, 255))
    label2 = font.render("10 Hz", True, (255, 255, 255))
    label3 = font.render("100 Hz", True, (255, 255, 255))

    # --- Calculate Centered Positions ---
    # Center of first third: (W/6), second third: (W/2), third third: (5W/6)
    x1 = (screen_w // 6) - (label1.get_width() // 2)
    x2 = (screen_w // 2) - (label2.get_width() // 2)
    x3 = (5 * screen_w // 6) - (label3.get_width() // 2)

    # --- Draw Labels and Divider Lines ---
    y_offset = 60 # Vertical distance from the very top

    window.blit(label1, (x1, y_offset))
    window.blit(label2, (x2, y_offset))
    window.blit(label3, (x3, y_offset))

    # Optional: Draw divider lines to visually separate the zones
    pygame.draw.line(window, (60, 60, 60), (screen_w // 3, 0), (screen_w // 3, screen_h), 2)
    pygame.draw.line(window, (60, 60, 60), (2 * screen_w // 3, 0), (2 * screen_w // 3, screen_h), 2)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()