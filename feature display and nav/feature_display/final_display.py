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
# ---------------- CONFIG ----------------
RECORD_SECONDS = 4
SAMPLE_RATE = 16000
FEATURE_ALPHA = 230
MODEL_SIZE = "base"
DB_PATH = "district_maps.db"
#speech_active_lock = threading.Lock()
last_hovered_btn = None
last_speak_time = 0
SPEAK_COOLDOWN = 2 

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
#WIDTH, HEIGHT = info.current_w, info.current_h
#screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.FULLSCREEN)
LEFT_PANEL_WIDTH = 200

WIDTH, HEIGHT = 1080, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Voice-Controlled District Map")

BG_COLOR = (20, 20, 20)
LEFT_PANEL_COLOR = (40, 40, 40)
BUTTON_COLOR = (170, 170, 170)
BUTTON_HOVER = (140, 140, 140)
BUTTON_ACTIVE = (200, 50, 50)
TEXT_COLOR = (255, 255, 255)

font = pygame.font.SysFont("arial", 18)
title_font = pygame.font.SysFont("arial", 22, bold=True)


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
    # Use empty string or NULL for feature if None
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
    clean_feature = feature.strip().lower()
    cur.execute("SELECT image FROM district_images WHERE district=? AND feature=?;", (district, feature.lower()))
    row = cur.fetchone()
    print(f"DB lookup: district={district}, feature={feature.lower()}, found={row is not None}")
    conn.close()
    if not row:
        return None
    blob = row[0]
    # Use a temporary file to write the blob data so Pygame can load it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
        temp_file.write(blob)
        temp_path = temp_file.name

    surf = None
    try:
        # 1. Load the image and convert to a standard pixel format
        img = pygame.image.load(temp_path).convert()
        # 2. Set black (0,0,0) as the transparent color
        img.set_colorkey((0, 0, 0))
        img = pygame.transform.scale(img, (WIDTH - LEFT_PANEL_WIDTH - 40, HEIGHT - 80))
        surf = img
    except Exception as e:
        print(f"Image load error: {e}")
    finally:
        # 3. Clean up the temporary file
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

# ---------------- VOICE & COMMAND ----------------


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
    # same as your existing parse_command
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

# ---------------- LOAD & FEATURE ----------------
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



def load_feature_from_db(district, feature):
    surf = get_feature_image_from_db(district, feature)
    if not surf:
        raise FileNotFoundError(f"Feature '{feature}' not found in database for district {district}")
    return surf

def open_image_file_dialog():
    file_path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp")]
    )
    if not file_path:
        return None, None

    # 1. Ask for district name
    district = simple_text_input("Enter district name for this image:")
    if not district:
        return None, None

    try:
        # 2. Read binary data for the image
        with open(file_path, 'rb') as f:
            img_blob = f.read()

        # 3. Store it in SQLite (as base map, feature=None)
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO district_images (district, feature, image)
            VALUES (?, NULL, ?);
        """, (district, sqlite3.Binary(img_blob)))
        conn.commit()
        conn.close()

        print(f"Inserted base image for district: {district}")
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT district, LENGTH(image) FROM district_images;")
        print(cur.fetchall())
        conn.close()


        # 4. Load and display the image
        img = pygame.image.load(file_path)
        img = pygame.transform.scale(img, (WIDTH - LEFT_PANEL_WIDTH - 40, HEIGHT - 80))
        return img, district

    except Exception as e:
        print("Error inserting base image:", e)
        return None, None


def simple_text_input(prompt):
    import tkinter.simpledialog
    return tkinter.simpledialog.askstring("Input", prompt, parent=tk_root)

def process_voice_command():
    global status_text, is_listening, last_command, base_image, current_district, active_features, feature_surfaces
    
    is_listening = True
    status_text = "Listening..."
    pygame.display.flip()
    
    # --- This list defines your 4 main intents + "remove" alias ---
    INTENT_LIST = ["open", "add", "delete", "remove", "speak"]
    
    try:
        wav = record_audio()
        status_text = "Processing..."
        pygame.display.flip()
        cmd = transcribe_audio(wav)
        os.remove(wav)
        
        last_command = cmd # Store what was heard
        
        words = cmd.split()
        if not words:
            status_text = "Could not hear you."
            threading.Thread(target=lambda: threaded_speak("I could not hear you.")).start()
            return
            
        first_word = words[0]
        target_text = " ".join(words[1:])
        
        # 1. Find the best matching INTENT from the first word
        matches = get_close_matches(first_word, INTENT_LIST, n=1, cutoff=0.5) # Using 0.6 cutoff
        
        if not matches:
            status_text = f"Unknown command: {first_word}"
            threading.Thread(target=lambda: threaded_speak(f"I didn't understand the command {first_word}. Please start with open, add, delete, or speak.")).start()
            return
            
        intent = matches[0]
        
        # ==========================================================
        # HANDLE "OPEN"
        # ==========================================================
        if intent == "open":
            if not target_text:
                 status_text = "Say 'open' and a district."
                 threading.Thread(target=lambda: threaded_speak("Please say 'open' followed by a district name.")).start()
                 return
                 
            target = get_best_district(target_text.title())
            if not target:
                status_text = f"District not found: {target_text}"
                threading.Thread(target=lambda: threaded_speak(f"District {target_text} not found.")).start()
                return
                
            try:
                load_base(target) # This function already sets current_district, etc.
                status_text = f"Opened {target}"
                threading.Thread(target=lambda: threaded_speak(f"Opened district {target}")).start()
            except FileNotFoundError:
                status_text = f"No map for {target}"
                threading.Thread(target=lambda: threaded_speak(f"District {target} not found.")).start()

        # ==========================================================
        # HANDLE "ADD"
        # ==========================================================
        elif intent == "add":
            if not target_text:
                 status_text = "Say 'add' and a feature."
                 threading.Thread(target=lambda: threaded_speak("Please say 'add' followed by a feature name.")).start()
                 return
                 
            if not current_district:
                threading.Thread(target=lambda: threaded_speak("Please open a district first.")).start()
                status_text = "No district loaded."
                return

            if len(active_features) >= 3:
                status_text = "Maximum 3 features can be shown."
                threading.Thread(target=lambda: threaded_speak("Maximum three features can be displayed. Remove one to add another.")).start()
                return

            best_feature = get_best_feature(target_text, ALLOWED_FEATURES)
            print(f"Feature requested: {target_text} | Matched: {best_feature}")

            if not best_feature:
                status_text = f"No matching feature for '{target_text}'"
                threading.Thread(target=lambda: threaded_speak(f"Feature {target_text} not found.")).start()
                return

            try:
                surf = get_feature_image_from_db(current_district, best_feature)
                if surf:
                    base_image = None  # <--- HIDE the base map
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

        # ==========================================================
        # HANDLE "REMOVE" / "DELETE"
        # ==========================================================
        elif intent in ["remove", "delete"]:
            if not target_text:
                 status_text = "Say 'remove' and a feature."
                 threading.Thread(target=lambda: threaded_speak("Please say 'remove' followed by a feature name.")).start()
                 return
                 
            if not current_district:
                threading.Thread(target=lambda: threaded_speak("Please open a district first.")).start()
                status_text = "No district loaded."
                return

            best_feature = get_best_feature(target_text, ALLOWED_FEATURES)
            print(f"Feature remove requested: {target_text} | Matched: {best_feature}")

            if not best_feature:
                status_text = f"No matching feature for '{target_text}'"
                threading.Thread(target=lambda: threaded_speak(f"Feature {target_text} not found.")).start()
                return

            if best_feature in active_features:
                active_features.remove(best_feature)
                if best_feature in feature_surfaces:
                    del feature_surfaces[best_feature] 
                status_text = f"Removed {best_feature}"
                threading.Thread(target=lambda: threaded_speak(f"Removed {best_feature} from display.")).start()
            else:
                status_text = f"{best_feature} not active."
                threading.Thread(target=lambda: threaded_speak(f"{best_feature} is not currently visible.")).start()

        # ==========================================================
        # HANDLE "SPEAK" (list features)
        # ==========================================================
        elif intent == "speak":
            if not active_features:
                threading.Thread(target=lambda: threaded_speak("No features active.")).start()
                status_text = "No active features."
            else:
                features = ", ".join(active_features)
                threading.Thread(target=lambda: threaded_speak(f"Active features are {features}")).start()
                status_text = f"Active: {features}"

    except Exception as e:
        print("Error:", e)
        threading.Thread(target=lambda: threaded_speak("Sorry, I couldn't process that.")).start()
        status_text = "Error in command."
    finally:
        is_listening = False


def normalize_feature_key(text):
    # Remove punctuation from both ends, convert to lowercase, flatten whitespace/hyphens
    text = text.strip().lower()
    text = text.strip(string.punctuation + " ")
    words = re.split(r'[\s\-]+', text)
    key = " ".join(word for word in words if word)
    return key



def get_best_feature(requested, allowed_features):
    requested_norm = normalize_feature_key(requested)
    allowed_norm = [normalize_feature_key(f) for f in allowed_features]
    matches = get_close_matches(requested_norm, allowed_norm, n=1, cutoff=0.3)
    if matches:
        idx = allowed_norm.index(matches[0])
        return allowed_features[idx]
    return None


# New Feature: process voice input specifically for adding DB feature overlays


def threaded_speak(msg):
    local_tts = pyttsx3.init('sapi5')
    try:
        local_tts.say(msg)
        local_tts.runAndWait()
    except Exception as e:
        print("TTS error:", e)
    del local_tts



# ---------------- UI DRAW ----------------
def draw_ui(mouse_pos):
    screen.fill(BG_COLOR)
    pygame.draw.rect(screen, LEFT_PANEL_COLOR, (0, 0, LEFT_PANEL_WIDTH, HEIGHT))

    btn_width = 150
    btn_height = 48
    btn_gap = 30  # generous spacing for neat look
    btn_top_margin = 48
    btn_bottom_margin = 48

    # Center buttons vertically in panel
    button_labels = [
        ("🎤 Voice Input", voice_btn),
        ("Open Image", open_img_btn)
    ]
    n_btns = len(button_labels)
    total_btns_height = n_btns * btn_height + (n_btns - 1) * btn_gap
    first_btn_y = max((HEIGHT - total_btns_height)//2, 30)

    # Title near top left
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

    # Place status/info at bottom left, stacked downwards
    info_x = 20
    info_y = HEIGHT - 120   # anchor 120px above window bottom (adjust for font size!)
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


    # Instructions in center panel if nothing loaded
    if not base_image and not active_features:
        msg = font.render("Say 'Open <district>' to load map, or click 'Open Image'.", True, (200, 200, 200))
        screen.blit(msg, (LEFT_PANEL_WIDTH + 60, HEIGHT // 3))

    # Images/features on main panel
    if base_image:
        screen.blit(base_image, (LEFT_PANEL_WIDTH + 20, 40))
    for i, feat in enumerate(active_features):
        if feat in feature_surfaces:
            # Choose mask/pattern
            if i == 0:
                mask = white_mask
            elif i == 1:
                mask = radial_mask
            elif i == 2:
                mask = dot_mask
            else:
                mask = None
            # If there is a mask, blend it over the surface
            feat_surf = feature_surfaces[feat].copy()
            if mask:
                feat_surf.blit(mask, (0,0), special_flags=pygame.BLEND_RGBA_MULT)
            screen.blit(feat_surf, (LEFT_PANEL_WIDTH + 20, 40))


# Load pattern images globally
radial_mask = pygame.image.load(r"D:\map ps\New folder\extracted_features\texture_2.png").convert()
dot_mask = pygame.image.load(r"D:\map ps\New folder\extracted_features\texture_3.jpg").convert()

# Scale masks
radial_mask = pygame.transform.scale(radial_mask, (WIDTH - LEFT_PANEL_WIDTH - 40, HEIGHT - 80))
dot_mask = pygame.transform.scale(dot_mask, (WIDTH - LEFT_PANEL_WIDTH - 40, HEIGHT - 80))

def create_white_mask(size):
    surf = pygame.Surface(size)
    surf.fill((255, 255, 255))
    return surf

white_mask = create_white_mask((WIDTH - LEFT_PANEL_WIDTH - 40, HEIGHT - 80))
   

# ---------------- MAIN ----------------
def main():
    global base_image, current_district
    
    '''
    if os.path.exists("district_maps.db"):
        os.remove("district_maps.db")
        print("Deleted old database file: district_maps.db")
    else:
        print("No old database file found.")
    '''
    init_db()
    # ----------- Bulk Insert Feature Overlays for Perambalur -----------
    for feature_file, feature_name in [
    ("district boundary.png", "district boundary"),
    ("river boundary.png", "river boundary"),
    ("state highway.png", "state highway"),
    ("firka boundary.png", "firka boundary"),
    ("forest boundary.png", "forest boundary"),
    ("national highway.png", "national highway"),
    ("police station.png", "police station")]:
        path = f"extracted_features/{feature_file}"
        print(f"Checking file: {path}, Exists: {os.path.exists(path)}")
        if not os.path.exists(path):
            print(f"File not found: {path}")
            continue
        try:
            insert_district_image("Perambalur", feature_name, path)
            print(f"Inserted: {feature_name}")
        except Exception as e:
            print(f"Error inserting {feature_name}: {e}")

     # ----------- DEBUG: Print all features for Perambalur -----------
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    for row in cur.execute("SELECT district, feature FROM district_images WHERE district='Perambalur';"):
        print(row)
    conn.close()
    # Load pattern images
    



  

    # ---------------------------------------------------------------

    clock = pygame.time.Clock()
    while True:
        mouse_pos = pygame.mouse.get_pos()
        

        draw_ui(mouse_pos)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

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

        pygame.display.flip()
        clock.tick(30)

if __name__ == "__main__":
    main()
