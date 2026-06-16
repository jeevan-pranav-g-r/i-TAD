import pygame
import cv2
import numpy as np
import time
import csv
import os
import requests
import threading

# ---------------- ESP CONFIG ----------------
ESP_IP = "10.243.135.90"
freq = 50
duty_bright = 50
duty_dark = 100

last_state = None
session = requests.Session()

# --- Threaded Network Helper ---
def send_esp_worker(url):
    """Executes the network request in a background thread."""
    try:
        session.get(url, timeout=0.2) # Short timeout to prevent thread pile-up
    except Exception as e:
        # Silently fail to keep the UI smooth during connection blips
        pass

def send_esp(val):
    global last_state
    state = (val == "0")  # True = bright, False = dark

    if state == last_state:
        return

    last_state = state
    duty = duty_bright if state else duty_dark
    target_url = f"http://{ESP_IP}/set?freq={freq}&duty={duty}"

    # Fire and forget the request in a new thread
    threading.Thread(target=send_esp_worker, args=(target_url,), daemon=True).start()

# ---------------- Pygame Setup ----------------
pygame.init()
info = pygame.display.Info()
SCREEN_W, SCREEN_H = info.current_w, info.current_h
screen = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.FULLSCREEN)
pygame.display.set_caption("TUI")

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
FONT_BIG = pygame.font.Font(None, int(SCREEN_H * 0.08))
FONT_MED = pygame.font.Font(None, int(SCREEN_H * 0.055))
FONT_SMALL = pygame.font.Font(None, int(SCREEN_H * 0.045))
clock = pygame.time.Clock()

# ---------------- Layout & Assets ----------------
TOP = int(SCREEN_H * 0.06)
SPACE_L = int(SCREEN_H * 0.15)
SPACE_M = int(SCREEN_H * 0.07)
SPACE_S = int(SCREEN_H * 0.05)

# Toggle Config
toggle_w, toggle_h = 280, 110
toggle_x = SCREEN_W // 2 - toggle_w // 2
toggle_y = TOP + SPACE_L + SPACE_S
toggle_state = False
toggle_drag = False
toggle_knob_x = toggle_x + 10

# Load Toggle Texture
TOGGLE_IMG_PATH = r"D:\symposium\img6.png"
toggle_pattern = cv2.imread(TOGGLE_IMG_PATH, cv2.IMREAD_GRAYSCALE)
toggle_pattern = cv2.resize(toggle_pattern, (toggle_w, toggle_h))
toggle_surf = pygame.image.load(TOGGLE_IMG_PATH).convert()
toggle_surf = pygame.transform.smoothscale(toggle_surf, (toggle_w, toggle_h))
toggle_surf.set_alpha(40)

# Slider Config
IMG_PATH = r"D:\symposium\img4.jpg"
stripe_image = pygame.image.load(IMG_PATH).convert()
orig_w, orig_h = stripe_image.get_width(), stripe_image.get_height()
display_w = int(SCREEN_W - (SCREEN_W * 0.12))
scale = display_w / orig_w
display_h = int(orig_h * scale)
stripe_image = pygame.transform.smoothscale(stripe_image, (display_w, display_h))
stripe_x = SCREEN_W // 2 - display_w // 2
stripe_y = toggle_y + toggle_h + SPACE_L + SPACE_S

stripe_gray = cv2.imread(IMG_PATH, cv2.IMREAD_GRAYSCALE)
stripe_gray = cv2.resize(stripe_gray, (display_w, display_h))

handle_w = int(display_w * 0.018)
handle_h = display_h + 26
handle_x = stripe_x + display_w // 2 - handle_w // 2
handle_y = stripe_y - 13
handle_drag = False
rating = 3

# Submit Button
button_w, button_h = int(SCREEN_W * 0.18), int(SCREEN_H * 0.08)
button_x = SCREEN_W // 2 - button_w // 2
button_y = SCREEN_H - button_h - int(SCREEN_H * 0.06)
button_pressed = False

# ---------------- UI Helpers ----------------
def draw_toggle(surface, x, y, w, h, state, dragging, drag_x):
    pygame.draw.rect(surface, BLACK, (x, y, w, h), border_radius=h//2)
    pygame.draw.rect(surface, WHITE, (x, y, w, h), width=3, border_radius=h//2)
    r = h // 2 - 10
    cy = y + h // 2
    cx = drag_x if dragging else (x + w - r - 10 if state else x + r + 10)
    cx = max(x + r + 10, min(cx, x + w - r - 10))
    pygame.draw.circle(surface, WHITE, (int(cx), cy), r)
    return cx, r

def save_feedback(feedback):
    file_path = r"D:\symposium\feedback2.csv"
    file_exists = os.path.isfile(file_path)
    with open(file_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "expectations_met", "rating"])
        if not file_exists: writer.writeheader()
        writer.writerow(feedback)

# ---------------- Main Loop ----------------
running = True
while running:
    mx, my = pygame.mouse.get_pos()
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

        if event.type == pygame.MOUSEBUTTONDOWN:
            # Toggle Logic
            knob_x, knob_r = draw_toggle(screen, toggle_x, toggle_y, toggle_w, toggle_h, toggle_state, False, 0)
            if (mx - knob_x)**2 + (my - (toggle_y + toggle_h//2))**2 <= knob_r**2:
                toggle_drag = True
            
            # Slider Logic
            if handle_x <= mx <= handle_x + handle_w and handle_y <= my <= handle_y + handle_h:
                handle_drag = True
            elif stripe_x <= mx <= stripe_x + display_w and stripe_y <= my <= stripe_y + display_h:
                handle_x = mx - handle_w//2
            
            # Submit Logic
            if button_x <= mx <= button_x + button_w and button_y <= my <= button_y + button_h:
                button_pressed = True

        if event.type == pygame.MOUSEBUTTONUP:
            if button_pressed and button_x <= mx <= button_x + button_w and button_y <= my <= button_y + button_h:
                feedback = {"expectations_met": "Yes" if toggle_state else "No", "rating": rating, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
                save_feedback(feedback)
            
            handle_drag = False
            toggle_drag = False
            button_pressed = False

        if event.type == pygame.MOUSEMOTION:
            if handle_drag:
                handle_x = max(stripe_x, min(mx - handle_w//2, stripe_x + display_w - handle_w))
            if toggle_drag:
                toggle_knob_x = max(toggle_x + 10, min(mx, toggle_x + toggle_w - 10))
                toggle_state = (toggle_knob_x > (toggle_x + toggle_w // 2))

    # ---------------- Haptic Logic (Lightning Fast) ----------------
    if stripe_x <= mx < stripe_x + display_w and stripe_y <= my < stripe_y + display_h:
        px = int((mx - stripe_x) * stripe_gray.shape[1] / display_w)
        py = int((my - stripe_y) * stripe_gray.shape[0] / display_h)
        send_esp("0" if stripe_gray[py, px] > 128 else "1")
    elif toggle_x <= mx < toggle_x + toggle_w and toggle_y <= my < toggle_y + toggle_h:
        px = int((mx - toggle_x) * toggle_pattern.shape[1] / toggle_w)
        py = int((my - toggle_y) * toggle_pattern.shape[0] / toggle_h)
        send_esp("0" if toggle_pattern[py, px] > 128 else "1")
    else:
        # Global brightness check
        screen_pixel = screen.get_at((mx, my))
        brightness = (screen_pixel.r + screen_pixel.g + screen_pixel.b) / 3
        send_esp("0" if brightness > 128 else "1")

    # Rating Calculation
    rating = max(1, min(5, int(((handle_x + handle_w//2) - stripe_x) // (display_w / 5)) + 1))

    # ---------------- Drawing ----------------
    screen.fill(BLACK)
    title = FONT_BIG.render("TUI", True, WHITE)
    screen.blit(title, (SCREEN_W//2 - title.get_width()//2, TOP))
    
    q1 = FONT_MED.render("1. Toggle button", True, WHITE)
    screen.blit(q1, (SCREEN_W//2 - q1.get_width()//2, TOP + SPACE_L))
    
    draw_toggle(screen, toggle_x, toggle_y, toggle_w, toggle_h, toggle_state, toggle_drag, toggle_knob_x)
    screen.blit(toggle_surf, (toggle_x, toggle_y))

    q2 = FONT_MED.render("2. Slider (double tap to move the slider)", True, WHITE)
    screen.blit(q2, (SCREEN_W//2 - q2.get_width()//2, stripe_y - SPACE_M))

    # Slider Drawing
    stripe_surf_alpha = stripe_image.copy()
    stripe_surf_alpha.set_alpha(60)
    screen.blit(stripe_surf_alpha, (stripe_x, stripe_y))
    pygame.draw.rect(screen, WHITE, (stripe_x, stripe_y + display_h // 2 - 2, display_w, 4), border_radius=2)
    pygame.draw.rect(screen, WHITE, (handle_x, handle_y, handle_w, handle_h), width=4, border_radius=10)

    rating_text = FONT_SMALL.render(f"Current Position: {rating} / 5", True, WHITE)
    screen.blit(rating_text, (SCREEN_W//2 - rating_text.get_width()//2, stripe_y + display_h + 30))

    # Submit Button
    btn_color = (150, 150, 150) if button_pressed else WHITE
    pygame.draw.rect(screen, btn_color, (button_x, button_y, button_w, button_h), border_radius=15)
    btn_label = FONT_MED.render("Submit", True, BLACK)
    screen.blit(btn_label, (button_x + button_w//2 - btn_label.get_width()//2, button_y + button_h//2 - btn_label.get_height()//2))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()