# This is your NEW main file. Run this one.
# ---
# It imports all your existing code.
# Make sure your other files are in the same folder:
# navigation.py, voice_processor.py, georef.py, nav.py, pycpd_transform.py
# AND your new file: final_display.py
# ---

import pygame
import sys
import time
import subprocess  # <--- NEW: To run external scripts

from navigation import find_route
from voice_processor import VoiceProcessor, QueryProcessor

# --- 1. Load All Models (This happens once at the start) ---
print("Loading all models... This may take a moment.")
try:
    voice_proc = VoiceProcessor(model_size="base")
    query_proc = QueryProcessor(model_name="google/flan-t5-large")
except Exception as e:
    print(f"Fatal Error loading models: {e}")
    print("Please ensure you have an internet connection and all packages are installed.")
    sys.exit(1)

print("\n--- Voice Navigation System Ready (UI Mode) ---")

# --- 2. Pygame Setup ---
pygame.init()
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 400
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Voice Navigation Control")

# Fonts
title_font = pygame.font.Font(None, 48)
status_font = pygame.font.Font(None, 32)
button_font = pygame.font.Font(None, 40)
small_font = pygame.font.Font(None, 28)  # <--- NEW: For the small button

# Colors
COLOR_BACKGROUND = (30, 30, 30)
COLOR_TEXT = (230, 230, 230)
COLOR_IDLE = (0, 170, 0)      # Green
COLOR_LISTEN = (200, 0, 0)     # Red
COLOR_PROCESS = (230, 140, 0) # Orange
COLOR_BLUE = (0, 100, 200)       # <--- NEW: For the display button

# --- 3. UI Elements ---
BUTTON_RECT = pygame.Rect(SCREEN_WIDTH // 2 - 150, 200, 300, 100)

# <--- NEW: Top-right button for final_display.py ---
DISPLAY_BUTTON_RECT = pygame.Rect(SCREEN_WIDTH - 160, 10, 150, 50) # x, y, width, height
DISPLAY_SCRIPT = "final_display.py"
PYTHON_COMMAND = sys.executable  # <--- NEW: Best way to call Python

# --- 4. Application State ---
# This dictionary holds all our "state" variables
app_data = {
    "state": "IDLE",  # "IDLE", "LISTENING", "PROCESSING"
    "status_text": "Ready. Press the button to speak."
}

def draw_ui():
    """Helper function to draw everything on the screen."""
    
    screen.fill(COLOR_BACKGROUND)

    # --- 1. Draw Title ---
    title_surf = title_font.render("Voice Navigation", True, COLOR_TEXT)
    title_rect = title_surf.get_rect(center=(SCREEN_WIDTH // 2, 60))
    screen.blit(title_surf, title_rect)

    # --- 2. Draw Status Text ---
    status_surf = status_font.render(app_data["status_text"], True, COLOR_TEXT)
    status_rect = status_surf.get_rect(center=(SCREEN_WIDTH // 2, 130))
    screen.blit(status_surf, status_rect)

    # --- 2.5. Draw Display Button (NEW) ---
    pygame.draw.rect(screen, COLOR_BLUE, DISPLAY_BUTTON_RECT, border_radius=10)
    disp_text_surf = small_font.render("Run Display", True, COLOR_TEXT)
    disp_text_rect = disp_text_surf.get_rect(center=DISPLAY_BUTTON_RECT.center)
    screen.blit(disp_text_surf, disp_text_rect)
    # --- End of new drawing ---

    # --- 3. Draw Main Button ---
    button_color = COLOR_IDLE
    button_text = "Speak Command"
    
    if app_data["state"] == "LISTENING":
        button_color = COLOR_LISTEN
        button_text = "Listening..."
    elif app_data["state"] == "PROCESSING":
        button_color = COLOR_PROCESS
        button_text = "Processing..."

    pygame.draw.rect(screen, button_color, BUTTON_RECT, border_radius=15)
    
    text_surf = button_font.render(button_text, True, (255, 255, 255))
    text_rect = text_surf.get_rect(center=BUTTON_RECT.center)
    screen.blit(text_surf, text_rect)

    # --- 4. Update the display ---
    pygame.display.flip()


# <--- NEW: Function to run the display script ---
# <--- NEW: Function to run the display script ---
def run_display_script():
    """
    Runs the final_display.py script in a new process.
    """
    print(f"\nClosing navigation and running '{DISPLAY_SCRIPT}'...")
    try:
        # Use Popen to run the script without blocking
        subprocess.Popen([PYTHON_COMMAND, DISPLAY_SCRIPT])
        
    except FileNotFoundError:
        print(f"ERROR: Could not find '{DISPLAY_SCRIPT}'.")
        print("Please make sure it's in the same folder.")
    except Exception as e:
        print(f"An unexpected error occurred while running {DISPLAY_SCRIPT}: {e}")
# --- End of replaced function ---
# --- End of new function ---


def run_voice_pipeline():
    """
    This function runs the entire voice-to-route pipeline.
    It will block the UI, so we update the UI *before* calling it.
    """
    
    # --- Step 1: Listen ---
    app_data["state"] = "LISTENING"
    app_data["status_text"] = "Listening... Speak now."
    draw_ui()  # Update screen *before* blocking call
    
    user_text = voice_proc.listen_and_transcribe()
    
    if not user_text:
        print("Could not understand audio.")
        app_data["state"] = "IDLE"
        app_data["status_text"] = "Error: Could not hear audio. Try again."
        return  # Exit the function

    print(f"\nHeard: '{user_text}'")

    # --- Step 2: Parse & Process ---
    app_data["state"] = "PROCESSING"
    app_data["status_text"] = f"Processing: '{user_text[:40]}...'"
    draw_ui()  # Update screen *before* blocking call
    
    data = query_proc.parse_query(user_text)
    
    if not data:
          print("Failed to parse request into a start/end point.")
          app_data["state"] = "IDLE"
          app_data["status_text"] = "Error: Failed to parse request."
          return

    print(f"Parsed Request: {data}")

    # --- Step 3: Run Navigation ---
    try:
        start = data.get("start_point")
        end = data.get("end_point")
        constraints = data.get("constraints", [])

        if not start or not end:
            print("Error: Could not determine a valid start or end point.")
            app_data["state"] = "IDLE"
            app_data["status_text"] = "Error: Missing start or end point."
            return

        print("\n--- Starting Navigation Pipeline ---")
        # This call will block and open the Matplotlib window
        find_route(start, end, constraints)
        print("--- Navigation Pipeline Finished ---")
        
        app_data["status_text"] = "Route complete. Ready for new command."

    except Exception as e:
        print(f"An unexpected error occurred during the navigation process: {e}")
        app_data["status_text"] = "Error during navigation."

    # --- 4. Return to IDLE ---
    app_data["state"] = "IDLE"


# --- 5. Main Game Loop ---
# --- 5. Main Game Loop ---
def main_loop():
    running = True
    clock = pygame.time.Clock()

    while running:
        # --- Event Handling ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            # Check for mouse click
            if event.type == pygame.MOUSEBUTTONDOWN:
                
                if app_data["state"] == "IDLE":
                    
                    # Check if the click was on the MAIN button
                    if BUTTON_RECT.collidepoint(event.pos):
                        run_voice_pipeline()
                        
                    # Check if the click was on the DISPLAY button
                    elif DISPLAY_BUTTON_RECT.collidepoint(event.pos):
                        run_display_script()
                        running = False  # <--- MODIFIED: Tell the loop to stop
                
                else:
                    # If not IDLE, print a message (useful for debugging)
                    print("Ignoring click: process is already running.")
                    

        # --- Drawing ---
        # Only draw if the loop is still supposed to be running
        if running:  # <--- MODIFIED: Check if we are still running
            draw_ui()

        # --- Frame Limiter ---
        clock.tick(30)  # Limit to 30 FPS

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main_loop()