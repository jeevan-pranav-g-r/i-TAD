# updated_voice_map_with_pattern_slider.py
import pygame
import sys
import json
import sounddevice as sd
from scipy.io.wavfile import write
import tempfile
from faster_whisper import WhisperModel
import pyttsx3
import os
import threading
import re
from difflib import get_close_matches
import sqlite3
import tkinter as tk
from tkinter import filedialog
import time
import string
import numpy as np
import serial

# ---------------- CONFIG ----------------
RECORD_SECONDS = 4
SAMPLE_RATE = 16000
MODEL_SIZE = "base"
DB_PATH = "district_maps.db"

DISTRICTS = [
    "Ariyalur", "Chengalpattu", "Chennai", "Coimbatore", "Cuddalore", "Dindigul",
    "Erode", "Kallakurichi", "Kancheepuram", "Kanyakumari", "Karur", "Krishnagiri",
    "Madurai", "Mayiladuthurai", "Nagapattinam", "Namakkal", "Nilgiris", "Perambalur",
    "Pudukkottai", "Ramanathapuram", "Ranipet", "Salem", "Sivagangai", "Tenkasi", "Thanjavur",
    "Theni", "Tiruchirappalli", "Tirunelveli", "Tiruppur", "Tiruvallur", "Tiruvannamalai",
    "Tuticorin", "Vellore", "Viluppuram", "Virudhunagar"
]

ALLOWED_FEATURES = [
    "district boundary",
    "river boundary",
    "forest boundary",
    "firka boundary",
    "national highway",
    "state highway",
    "police station"
]

# ---------------- INIT ----------------
tk_root = tk.Tk()
tk_root.withdraw()

pygame.init()
info = pygame.display.Info()

# UI sizing same as earlier
LEFT_PANEL_WIDTH = 200
WIDTH, HEIGHT = 1080, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Voice-Controlled District Map (with Tactile Slider)")

BG_COLOR = (20, 20, 20)
LEFT_PANEL_COLOR = (40, 40, 40)
BUTTON_COLOR = (170, 170, 170)
BUTTON_HOVER = (140, 140, 140)
BUTTON_ACTIVE = (200, 50, 50)
TEXT_COLOR = (255, 255, 255)

font = pygame.font.SysFont("arial", 18)
title_font = pygame.font.SysFont("arial", 22, bold=True)

# ---------------- Arduino ----------------
try:
    arduino = serial.Serial('COM4', 9600, timeout=0.2)
    time.sleep(2)
    print("✅ Arduino connected on COM4")
except Exception as e:
    arduino = None
    print("⚠️ Arduino not connected:", e)

def send_vibration_pwm(val):
    """Send integer PWM (0-255) to Arduino as a newline-terminated message."""
    if not arduino:
        return
    try:
        arduino.write(f"{int(val)}\n".encode('utf-8'))
    except Exception as e:
        print("Arduino write error:", e)

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
      CREATE TABLE IF NOT EXISTS district_images (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          district TEXT NOT NULL,
          feature TEXT,
          image BLOB NOT NULL,
          UNIQUE(district, feature)
      )
    ''')
    conn.commit()
    conn.close()

def insert_district_image(district, feature, image_path):
    with open(image_path, 'rb') as f:
        img_blob = f.read()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    feature_val = feature.lower() if feature else None
    cur.execute("INSERT OR REPLACE INTO district_images (district, feature, image) VALUES (?, ?, ?);",
                (district, feature_val, sqlite3.Binary(img_blob)))
    conn.commit()
    conn.close()

def get_image_for_district(district):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT image FROM district_images WHERE district=? AND feature IS NULL;", (district,))
    result = cur.fetchone()
    conn.close()
    if result:
        temp_path = f"temp_{district}.png"
        with open(temp_path, "wb") as f:
            f.write(result[0])
        return temp_path
    return None

def get_feature_image_from_db(district, feature):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT image FROM district_images WHERE district=? AND feature=?;", (district, feature.lower()))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    blob = row[0]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
        temp_file.write(blob)
        temp_path = temp_file.name
    surf = None
    try:
        img = pygame.image.load(temp_path).convert()
        img.set_colorkey((0,0,0))
        img = pygame.transform.scale(img, (WIDTH - LEFT_PANEL_WIDTH - 40, HEIGHT - 80))
        surf = img
    except Exception as e:
        print("Image load error:", e)
    finally:
        os.unlink(temp_path)
    return surf

# ---------------- LOAD FASTER-WHISPER ----------------
print("Loading Faster-Whisper model...")
model = WhisperModel(MODEL_SIZE, device="cpu")
print("✅ Faster-Whisper ready.")

# ---------------- APP STATE ----------------
base_image = None
feature_surfaces = {}
active_features = []
current_district = None
status_text = "Press button and speak..."
is_listening = False
last_command = ""

voice_btn = pygame.Rect(25, 80, 150, 50)
open_img_btn = pygame.Rect(25, 150, 150, 40)

# ---------------- VOICE & COMMAND STUFF (kept same as yours) ----------------
def record_audio(seconds=RECORD_SECONDS):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    sd.wait()
    write(tmp.name, SAMPLE_RATE, audio)
    tmp.close()
    return tmp.name

def transcribe_audio(filepath):
    segments, _info = model.transcribe(filepath, beam_size=1, language="en")
    segments = list(segments)
    text = " ".join([seg.text for seg in segments]).strip().lower()
    print(f">>> Transcribed: {text}")
    return text

def get_best_district(name):
    matches = get_close_matches(name, DISTRICTS, n=1, cutoff=0.3)
    return matches[0] if matches else None

def parse_command(text):
    # kept your parse_command (unchanged)
    text = text.lower().strip()
    print(">>> Parsing:", text)
    if re.search(r"\b(open|show|display)\b", text):
        m = re.search(r"\b(open|show|display)\b\s+(.*)", text)
        if m:
            district = m.group(2).replace("district", "").replace("map", "").strip()
            best = get_best_district(district.title())
            return "open", best
    if re.search(r"\b(add|include|overlay)\b", text):
        m = re.search(r"\b(add|include|overlay)\b\s+(.*)", text)
        if m:
            feature = m.group(2).replace("feature", "").strip()
            return "add", feature
    if re.search(r"\b(remove|delete|hide)\b", text):
        m = re.search(r"\b(remove|delete|hide)\b\s+(.*)", text)
        if m:
            feature = m.group(2).replace("feature", "").strip()
            return "remove", feature
    if re.search(r"\b(list|what|which|show all)\b", text):
        return "list", None
    tokens = text.split()
    if len(tokens) == 1 and tokens[0] in ["rivers", "roads", "lakes", "forest"]:
        return "add", tokens[0]
    return None, None

def load_base(district):
    global base_image, current_district, active_features
    img_path = get_image_for_district(district)
    if not img_path or not os.path.exists(img_path):
        raise FileNotFoundError(f"No base map for {district}")
    img = pygame.image.load(img_path).convert()
    img = pygame.transform.scale(img, (WIDTH - LEFT_PANEL_WIDTH - 40, HEIGHT - 80))
    base_image = img
    current_district = district
    active_features = []

def get_best_feature(requested, allowed_features):
    requested_norm = normalize_feature_key(requested)
    allowed_norm = [normalize_feature_key(f) for f in allowed_features]
    matches = get_close_matches(requested_norm, allowed_norm, n=1, cutoff=0.3)
    if matches:
        idx = allowed_norm.index(matches[0])
        return allowed_features[idx]
    return None

def normalize_feature_key(text):
    text = text.strip().lower()
    text = text.strip(string.punctuation + " ")
    words = re.split(r'[\s\-]+', text)
    key = " ".join(word for word in words if word)
    return key

def threaded_speak(msg):
    local_tts = pyttsx3.init('sapi5')
    try:
        local_tts.say(msg)
        local_tts.runAndWait()
    except Exception as e:
        print("TTS error:", e)
    del local_tts

def process_voice_command():
    global status_text, is_listening, last_command, base_image, current_district, active_features, feature_surfaces
    is_listening = True
    status_text = "Listening..."
    pygame.display.flip()
    try:
        wav = record_audio()
        status_text = "Processing..."
        pygame.display.flip()
        cmd = transcribe_audio(wav)
        os.remove(wav)
        last_command = cmd
        # simple intent handling (as in your original function)
        intent, payload = parse_command(cmd)
        if intent == "open" and payload:
            try:
                load_base(payload)
                status_text = f"Opened {payload}"
                threading.Thread(target=lambda: threaded_speak(f"Opened district {payload}")).start()
            except FileNotFoundError:
                status_text = f"No map for {payload}"
                threading.Thread(target=lambda: threaded_speak(f"District {payload} not found.")).start()
        elif intent == "add" and payload:
            if not current_district:
                status_text = "No district loaded."
                threading.Thread(target=lambda: threaded_speak("Please open a district first.")).start()
            else:
                best_feature = get_best_feature(payload, ALLOWED_FEATURES)
                if not best_feature:
                    status_text = f"No matching feature for '{payload}'"
                    threading.Thread(target=lambda: threaded_speak(f"Feature {payload} not found.")).start()
                else:
                    try:
                        surf = get_feature_image_from_db(current_district, best_feature)
                        if surf:
                            base_image = None
                            feature_surfaces[best_feature] = surf
                            if best_feature not in active_features:
                                active_features.append(best_feature)
                            status_text = f"Added: {best_feature}"
                            threading.Thread(target=lambda: threaded_speak(f"Added {best_feature}")).start()
                        else:
                            status_text = f"No data for {best_feature}"
                            threading.Thread(target=lambda: threaded_speak(f"Feature {best_feature} not found.")).start()
                    except FileNotFoundError:
                        status_text = f"No data for {best_feature}"
                        threading.Thread(target=lambda: threaded_speak(f"Feature {best_feature} not found.")).start()
        elif intent in ["remove", "delete"] and payload:
            best_feature = get_best_feature(payload, ALLOWED_FEATURES)
            if best_feature and best_feature in active_features:
                active_features.remove(best_feature)
                if best_feature in feature_surfaces:
                    del feature_surfaces[best_feature]
                status_text = f"Removed {best_feature}"
                threading.Thread(target=lambda: threaded_speak(f"Removed {best_feature} from display.")).start()
            else:
                status_text = f"{payload} not active."
                threading.Thread(target=lambda: threaded_speak(f"{payload} is not currently visible.")).start()
        elif intent == "list":
            if not active_features:
                threading.Thread(target=lambda: threaded_speak("No features active.")).start()
                status_text = "No active features."
            else:
                features = ", ".join(active_features)
                threading.Thread(target=lambda: threaded_speak(f"Active features are {features}")).start()
                status_text = f"Active: {features}"
        else:
            status_text = "Unknown/unsupported command."
            threading.Thread(target=lambda: threaded_speak("Command not recognized.")).start()
    except Exception as e:
        print("Error:", e)
        threading.Thread(target=lambda: threaded_speak("Sorry, I couldn't process that.")).start()
        status_text = "Error in command."
    finally:
        is_listening = False

# ---------------- Slider: pattern generation ----------------

# Slider geometry (right side)
SLIDER_WIDTH = 120
SLIDER_MARGIN = 20
SLIDER_X = WIDTH - SLIDER_WIDTH - SLIDER_MARGIN
SLIDER_TOP = 40
SLIDER_BOTTOM = HEIGHT - 40
SLIDER_HEIGHT = SLIDER_BOTTOM - SLIDER_TOP

# Zoom mapping (slider position -> zoom)
zoom_min, zoom_max = 1.0, 8.0
current_zoom = 1.0
slider_y = SLIDER_BOTTOM  # handle position (initially bottom)
is_dragging_slider = False

def create_ratio_row(width, ratio_x):
    """Return a numpy 1D array (uint8) of length width with repeated pattern 1 white + x black"""
    pattern_size = 1 + ratio_x
    pattern = np.array([255] + [0] * ratio_x, dtype=np.uint8)
    repeats = (width // pattern_size) + 2
    row = np.tile(pattern, repeats)[:width]
    return row

def create_vertical_pattern_surface(width, height, ratios_bottom_to_top):
    """
    Create a pygame.Surface of size (width, height) where the vertical area
    is split into len(ratios_bottom_to_top) quarters from bottom to top,
    each quarter filled with repeated horizontal stripes according to ratio.
    ratios_bottom_to_top: list like [1,5,9,13] (bottom->top)
    """
    quarters = len(ratios_bottom_to_top)
    h_quarter = height // quarters
    array_img = np.zeros((height, width), dtype=np.uint8)

    for i, ratio in enumerate(ratios_bottom_to_top):
        # bottom->top: so quarter_index 0 -> bottom slice
        y0 = height - (i+1)*h_quarter
        y1 = height - i*h_quarter if (i < quarters - 1) else height
        # generate one row and tile vertically
        row = create_ratio_row(width, ratio)
        for y in range(y0, y1):
            array_img[y, :] = row

    # If there are leftover rows at the top due to integer division, fill with top-most pattern
    top_filled_until = height - quarters*h_quarter
    if top_filled_until > 0:
        top_row = create_ratio_row(width, ratios_bottom_to_top[-1])
        for y in range(0, top_filled_until):
            array_img[y, :] = top_row

    # Convert grayscale numpy array (H x W) to a 3-channel surface
    rgb = np.stack([array_img]*3, axis=2)  # H x W x 3
    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1,0,2)))  # pygame expects (W,H)
    return surf.convert()

# Build slider pattern surface with four ratios bottom->top: 1:1, 1:5, 1:9, 1:13
slider_pattern_surface = create_vertical_pattern_surface(SLIDER_WIDTH, SLIDER_HEIGHT, [1,5,9,13])

# Precompute a slightly translucent overlay so slider handle is visible
slider_overlay = pygame.Surface((SLIDER_WIDTH, SLIDER_HEIGHT), pygame.SRCALPHA)
slider_overlay.fill((0,0,0,0))  # currently fully transparent; keep it to allow changes later

# ---------------- UI DRAW ----------------
def draw_ui(mouse_pos):
    screen.fill(BG_COLOR)
    pygame.draw.rect(screen, LEFT_PANEL_COLOR, (0, 0, LEFT_PANEL_WIDTH, HEIGHT))

    btn_width = 150
    btn_height = 48
    btn_gap = 30
    btn_top_margin = 48
    btn_bottom_margin = 48

    button_labels = [
        ("🎤 Voice Input", voice_btn),
        ("Open Image", open_img_btn)
    ]
    n_btns = len(button_labels)
    total_btns_height = n_btns * btn_height + (n_btns - 1) * btn_gap
    first_btn_y = max((HEIGHT - total_btns_height)//2, 30)

    screen.blit(title_font.render("Voice Map Control", True, TEXT_COLOR), (20, 12))

    for i, (label, btn_rect) in enumerate(button_labels):
        rect_y = first_btn_y + i * (btn_height + btn_gap)
        btn_rect.x, btn_rect.y = 25, rect_y
        color = BUTTON_ACTIVE if (label == "🎤 Voice Input" and is_listening) else (BUTTON_HOVER if btn_rect.collidepoint(mouse_pos) else BUTTON_COLOR)
        pygame.draw.rect(screen, color, btn_rect, border_radius=10)
        label_surf = font.render(label, True, (0, 0, 0))
        screen.blit(label_surf, (
            btn_rect.x + (btn_width - label_surf.get_width()) // 2,
            btn_rect.y + (btn_height - label_surf.get_height()) // 2
        ))

    info_x = 20
    info_y = HEIGHT - 120
    text_gap = 28
    if status_text:
        screen.blit(font.render(f"Status: {status_text}", True, TEXT_COLOR), (info_x, info_y))
        info_y += text_gap
    if current_district:
        screen.blit(font.render(f"District: {current_district}", True, TEXT_COLOR), (info_x, info_y))
        info_y += text_gap
    if last_command:
        screen.blit(font.render(f"Heard: {last_command}", True, TEXT_COLOR), (info_x, info_y))
        info_y += text_gap

    # Main display area: base_image or feature overlays
    main_x = LEFT_PANEL_WIDTH + 20
    main_y = 40
    main_w = WIDTH - LEFT_PANEL_WIDTH - SLIDER_WIDTH - SLIDER_MARGIN - 40
    main_h = HEIGHT - 80

    if base_image:
        # apply uniform zoom and center-crop/pad to main area
        # scale base_image to current_zoom while preserving center
        w0, h0 = base_image.get_size()
        new_w = max(1, int(w0 * current_zoom))
        new_h = max(1, int(h0 * current_zoom))
        scaled = pygame.transform.scale(base_image, (new_w, new_h))
        # cropping logic to fit main_w x main_h
        x_start = max(0, (new_w - main_w)//2) if new_w > main_w else 0
        y_start = max(0, (new_h - main_h)//2) if new_h > main_h else 0
        crop_rect = pygame.Rect(x_start, y_start, min(main_w, new_w), min(main_h, new_h))
        subs = scaled.subsurface(crop_rect)
        # pad if smaller
        final_surf = pygame.Surface((main_w, main_h))
        final_surf.fill((0,0,0))
        final_surf.blit(subs, ((main_w - subs.get_width())//2, (main_h - subs.get_height())//2))
        screen.blit(final_surf, (main_x, main_y))
    else:
        # if no base image, show instructions
        msg = font.render("Say 'Open <district>' to load map, or click 'Open Image'.", True, (200,200,200))
        screen.blit(msg, (main_x + 20, main_h//3))

    # draw active features (blend)
    for i, feat in enumerate(active_features):
        if feat in feature_surfaces:
            feat_surf = feature_surfaces[feat].copy()
            screen.blit(feat_surf, (main_x, main_y))

    # Draw slider background (pattern) at right side
    # place at SLIDER_X, SLIDER_TOP
    screen.blit(slider_pattern_surface, (SLIDER_X, SLIDER_TOP))
    # overlay (if needed)
    screen.blit(slider_overlay, (SLIDER_X, SLIDER_TOP))

    # draw slider handle (visual indicator)
    handle_h = 20
    handle_w = SLIDER_WIDTH
    handle_x = SLIDER_X
    # clamp slider_y to [SLIDER_TOP, SLIDER_BOTTOM - handle_h]
    global slider_y
    if slider_y < SLIDER_TOP:
        slider_y = SLIDER_TOP
    if slider_y > SLIDER_BOTTOM:
        slider_y = SLIDER_BOTTOM
    pygame.draw.rect(screen, (220,220,220), (handle_x, slider_y - handle_h//2, handle_w, handle_h), border_radius=6)
    # draw zoom label
    zoom_label = font.render(f"Zoom: {current_zoom:.1f}x", True, (255,255,255))
    screen.blit(zoom_label, (SLIDER_X - 120, SLIDER_TOP - 10))

# ---------------- Main ----------------
def open_image_file_dialog():
    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp")]
    )
    if not file_path:
        return None, None
    district = simple_text_input("Enter district name for this image:")
    if not district:
        return None, None
    try:
        with open(file_path, 'rb') as f:
            img_blob = f.read()
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO district_images (district, feature, image)
            VALUES (?, NULL, ?);
        """, (district, sqlite3.Binary(img_blob)))
        conn.commit()
        conn.close()
        img = pygame.image.load(file_path).convert()
        img = pygame.transform.scale(img, (WIDTH - LEFT_PANEL_WIDTH - SLIDER_WIDTH - SLIDER_MARGIN - 40, HEIGHT - 80))
        return img, district
    except Exception as e:
        print("Error inserting base image:", e)
        return None, None

def simple_text_input(prompt):
    import tkinter.simpledialog
    return tkinter.simpledialog.askstring("Input", prompt, parent=tk_root)

def main():
    global base_image, current_district, status_text, slider_y, current_zoom, is_dragging_slider

    init_db()

    # (Optional) pre-insert features for debug - same as your original code
    # ... (kept out for brevity; you can keep your earlier bulk insert code here)

    clock = pygame.time.Clock()
    running = True
    last_sent_vib = None

    while running:
        mouse_pos = pygame.mouse.get_pos()
        mx, my = mouse_pos

        # event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if voice_btn.collidepoint(mouse_pos) and not is_listening:
                    threading.Thread(target=process_voice_command, daemon=True).start()
                elif open_img_btn.collidepoint(mouse_pos):
                    img, district = open_image_file_dialog()
                    if img is not None and district:
                        base_image = img
                        status_text = f"Loaded image for {district}."
                        current_district = district
                        active_features.clear()
                        feature_surfaces.clear()
                # If clicked within slider pattern surface, begin dragging & process vibration immediately
                if SLIDER_X <= mx <= SLIDER_X + SLIDER_WIDTH and SLIDER_TOP <= my <= SLIDER_BOTTOM:
                    is_dragging_slider = True
                    slider_y = my
                    # sample pixel and send vibration
                    local_x = mx - SLIDER_X
                    local_y = my - SLIDER_TOP  # 0..SLIDER_HEIGHT-1 (top is 0)
                    # convert to surface coordinates (pygame surface size = SLIDER_WIDTH x SLIDER_HEIGHT)
                    if 0 <= local_x < SLIDER_WIDTH and 0 <= local_y < SLIDER_HEIGHT:
                        px = int(local_x)
                        py = int(local_y)
                        # get color (surface's pixels are (R,G,B))
                        col = slider_pattern_surface.get_at((px, py))[0]
                        if col > 128:  # white pixel
                            send_vibration_pwm(255)
                            last_sent_vib = 255
                        else:
                            send_vibration_pwm(0)
                            last_sent_vib = 0
                    # update zoom based on slider position (bottom=1x, top=8x)
                    percent = 1 - (slider_y - SLIDER_TOP)/SLIDER_HEIGHT
                    current_zoom = zoom_min + percent * (zoom_max - zoom_min)

            elif event.type == pygame.MOUSEBUTTONUP:
                # stop dragging slider
                is_dragging_slider = False
                # optionally stop vibration when finger lifted:
                send_vibration_pwm(0)
                last_sent_vib = 0

            elif event.type == pygame.MOUSEMOTION:
                # if dragging, update slider handle & sample continuously
                if is_dragging_slider:
                    # update slider handle
                    slider_y = max(SLIDER_TOP, min(my, SLIDER_BOTTOM))
                    local_x = mx - SLIDER_X
                    local_y = my - SLIDER_TOP
                    percent = 1 - (slider_y - SLIDER_TOP)/SLIDER_HEIGHT
                    current_zoom = zoom_min + percent * (zoom_max - zoom_min)
                    if 0 <= local_x < SLIDER_WIDTH and 0 <= local_y < SLIDER_HEIGHT:
                        px = int(local_x)
                        py = int(local_y)
                        col = slider_pattern_surface.get_at((px, py))[0]
                        vib = 255 if col > 128 else 0
                        if vib != last_sent_vib:
                            send_vibration_pwm(vib)
                            last_sent_vib = vib

        # draw UI
        draw_ui(mouse_pos)

        pygame.display.flip()
        clock.tick(60)

    # cleanup
    try:
        if arduino:
            send_vibration_pwm(0)
            arduino.close()
    except Exception:
        pass
    pygame.quit()
    print("Exited.")

if __name__ == "__main__":
    main()
