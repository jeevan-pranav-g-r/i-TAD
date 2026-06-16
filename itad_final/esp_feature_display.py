import sys
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
    QWidget, QLineEdit, QPushButton, QLabel
)
from PyQt6.QtCore import QThread, pyqtSignal, QTimer
import matplotlib.patches as patches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
import numpy as np
import serial
import time


# --- Voice Recognition Thread ---
class VoiceInputThread(QThread):
    command_received = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.Microphone() as source:
            try:
                r.adjust_for_ambient_noise(source, duration=0.5)
                audio = r.listen(source, timeout=6, phrase_time_limit=6)
                if not self._running:
                    return
                text = r.recognize_google(audio)
                self.command_received.emit(text.lower())
            except Exception as e:
                print(f"Voice recognition error: {e}")
                self.command_received.emit("error")


# --- TTS Thread ---
class TTSThread(QThread):
    def __init__(self, text):
        super().__init__()
        self.text = text

    def run(self):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty('rate', 170)
            engine.setProperty('volume', 1.0)
            engine.say(self.text)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print(f"TTS error: {e}")


# --- Main Window ---
class MapWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI District Map")
        self.showFullScreen()
        self.current_district = None
        self.active_layers = []
        self.view_limits = None  # Add this to store [xmin, xmax, ymin, ymax]
        self.last_send_time = 0
        self.send_interval = 0.2  # Seconds (200ms). Adjust based on ESP32 stability.

        self.texture_configs = {
                'state_highways': {
                    'path': r"D:\itad_final\textures\i2.png", 
                    'buffer': 0.0015, 
                    'freq': 40, 'bright': 70, 'dark': 100
                },
                'national_highways': {
                    'path': r"D:\itad_final\textures\i2.png", 
                    'buffer': 0.0025, 
                    'freq': 50, 'bright': 50, 'dark': 100
                },
                'forests': {
                    'path': r"D:\itad_final\textures\i7.png", 
                    'buffer': None, 
                    'freq': 60, 'bright': 85, 'dark': 100
                },
                'waterways': {
                    'path': r"D:\itad_final\textures\i6.png", 
                    'buffer': 0.0015, 
                    'freq': 20, 'bright': 40, 'dark': 100
                },
                'district_boundary': {
                    'path': None, 
                    'buffer': 0.003, 
                    'freq': 80, 'bright': 30, 'dark': 100
                }
            }


        # ---------- ESP32 Setup ----------
        self.esp_ip = "10.243.135.151"  # Your ESP IP
        self.last_state = None 
        self.freq = 50
        self.duty_bright = 60
        self.duty_dark = 100
        
        # Remove Arduino Serial Setup
        self.arduino = None

        # ---------- Config ----------
        self.gpkg_path = r"D:\itad_final\data.gpkg"
        self.available_layers = [
            'state_highways', 'national_highways', 'forests',
            'waterways', 'district_boundary', 'places'
        ]
        self.colors = {
            'state_highways': '#FF9500', 'national_highways': '#FF3B30',
            'forests': '#4CD964', 'waterways': '#5AC8FA',
            'places': '#FFCC00', 'district_boundary': '#FFFFFF'
        }
        self.active_layers = []
        self.current_district = None

        # Layer synonyms mapping: synonyms -> canonical layer name
        self.layer_synonyms = {
            'waterways': ['water', 'river', 'rivers', 'stream', 'streams'],
            'forests': ['forest', 'trees', 'tree'],
            'national_highways': ['national highway', 'national highways', 'national', 'nh', 'n h', 'n-h'],
            'state_highways': ['state highway', 'state highways', 'state', 'sh', 's h'],
            'places': ['place', 'places', 'town', 'city', 'village'],
            'district_boundary': ['district boundary', 'boundary', 'district']
        }

        # ---------- UI ----------
        self.setStyleSheet("QMainWindow { background-color: #000; }")
        main = QWidget()
        self.setCentralWidget(main)
        self.layout = QVBoxLayout(main)
        self.layout.setContentsMargins(0, 0, 0, 0)

        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #5AC8FA; padding: 6px; font-size: 14px;")
        self.layout.addWidget(self.status_label)

        # Controls
        controls = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Try: open chennai, add highways, remove forests, speak features")
        self.input_field.setStyleSheet("""
            background: #1a1a1a; color: white; padding: 12px;
            font-size: 16px; border: 1px solid #444;
        """)
        self.input_field.returnPressed.connect(self.handle_text_input)

        self.btn_voice = QPushButton("Start Voice Input")
        self.btn_voice.setStyleSheet("""
            QPushButton {
                background-color: white;
                color: black;
                font-weight: bold;
                padding: 12px 25px;
                border-radius: 6px;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
            }
        """)
        self.btn_voice.clicked.connect(self.toggle_voice_input)

        controls.addWidget(self.input_field)
        controls.addWidget(self.btn_voice)
        self.layout.addLayout(controls)

        # Plot
        plt.style.use('dark_background')
        self.figure, self.ax = plt.subplots(figsize=(10, 10))
        self.figure.patch.set_facecolor('black')
        self.ax.set_facecolor('black')
        self.ax.axis('off')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect('button_press_event', self.on_click)    # Captures the initial touch
        self.canvas.mpl_connect('motion_notify_event', self.on_click)  # Captures the sliding movement
        self.canvas.mpl_connect('scroll_event', self.on_zoom)
        self.layout.addWidget(self.canvas)

        # Smooth drag + zoom
        self.feature_caches = {}
        self.voice_thread = None

    
    def on_click(self, event):
        if event.xdata is None or event.ydata is None:
            return 

        # 1. Pixel Check (Off-map or Black area = No Output)
        img = np.asarray(self.figure.canvas.renderer.buffer_rgba())
        inv_y = img.shape[0] - int(event.y)
        pixel = img[inv_y, int(event.x), :3]
        
        if np.mean(pixel) < 80:
            self.send_to_esp(0, 0, "Black Background")
            return

        # 2. Automatic Feature Recognition
        from shapely.geometry import Point
        # We create a tiny circle around the click instead of just a single point
        # This makes it much easier to hit thin rivers and roads
        click_point = Point(event.xdata, event.ydata).buffer(0.001) 
        
        hits = []
        for layer_name in self.active_layers:
            geom = self.feature_caches.get(layer_name)
            # Use intersects because we are now comparing two shapes (Circle and Feature)
            if geom and geom.intersects(click_point):
                hits.append((layer_name, geom.area))

        if hits:
            # Pick the "Smallest" feature (Automatic Priority)
            hits.sort(key=lambda x: x[1])
            matched_layer = hits[0][0]
            
            conf = self.texture_configs.get(matched_layer, {})
            self.send_to_esp(conf['freq'], conf['bright'], matched_layer)
        else:
            # White pixel but no specific feature (the general district land)
            self.send_to_esp(100, 50, "Generic White")
    
    def send_to_esp(self, freq, duty, label):
        current_state = (freq, duty)

        # STATE GATE: If this is the same as the last attempted state, STOP.
        if current_state == self.last_state:
            return

        # Update last_state IMMEDIATELY to prevent spamming the network
        self.last_state = current_state

        print(f"[DEBUG] CHANGE DETECTED -> New Feature: {label}")
        print(f"[DEBUG] Sending to ESP -> Freq: {freq}Hz, Duty: {duty}%")

        import requests
        try:
            url = f"http://{self.esp_ip}/set?freq={freq}&duty={duty}"
            # Increase timeout slightly to 0.5s for stability on shared Wi-Fi
            requests.get(url, timeout=0.5)
            print(f"Successfully updated ESP32 state.")
        except Exception:
            # We don't reset last_state here, so it won't try again until the feature changes
            print(f"ESP Timeout: Intended {label} but device {self.esp_ip} is unreachable.")

    def on_zoom(self, event):
        """Triggered by mouse wheel or two-finger pinch."""
        if event.xdata is None or event.ydata is None: return
        
        # Zoom factor
        scale_factor = 0.8 if event.button == 'up' else 1.2
        
        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()
        
        new_width = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_height = (cur_ylim[1] - cur_ylim[0]) * scale_factor
        
        # Calculate new bounds centered on the cursor/fingers
        rel_x = (cur_xlim[1] - event.xdata) / (cur_xlim[1] - cur_xlim[0])
        rel_y = (cur_ylim[1] - event.ydata) / (cur_ylim[1] - cur_ylim[0])
        
        self.locked_xlim = (event.xdata - new_width * (1 - rel_x), event.xdata + new_width * rel_x)
        self.locked_ylim = (event.ydata - new_height * (1 - rel_y), event.ydata + new_height * rel_y)
        
        self.plot_district() # Fast update
        
    # ---------- Utilities ----------
    def keyPressEvent(self, event):
        if event.key() == 16777216:  # ESC
            self.close()

    def speak(self, text):
        """Non-blocking TTS + UI status"""
        self.status_label.setText(text)
        print(f"[TTS] {text}")
        self.tts_thread = TTSThread(text)
        self.tts_thread.start()

    # ---------- Voice Control ----------
    def toggle_voice_input(self):
        if self.voice_thread and self.voice_thread.isRunning():
            # Stop listening
            self.status_label.setText("Voice input stopped")
            self.voice_thread.stop()
            try:
                # safe terminate attempt
                self.voice_thread.terminate()
            except Exception:
                pass
            self.btn_voice.setText("Start Voice Input")
            return

        # Start listening
        self.status_label.setText("Listening...")
        self.btn_voice.setText("Stop Listening")
        self.voice_thread = VoiceInputThread()
        self.voice_thread.command_received.connect(self.handle_voice_result)
        self.voice_thread.start()

    def handle_voice_result(self, text):
        self.btn_voice.setText("Start Voice Input")
        if text == "error" or not text.strip():
            self.speak("Didn't catch that.")
            return
        self.input_field.setText(text)
        self.process_command(text)

    # ---------- Command helpers ----------
    def normalize_action(self, text):
        """Map fuzzy or similar words to correct commands."""
        import difflib
        # expand 'add' synonyms to include 'and','at','will' etc.
        possible = {
            "open": ["open", "oppen", "hoppen"],
            "add": ["add", "at", "and", "ad", "had", "will", "and/or", "an"],
            "remove": ["remove", "delete", "del", "erase", "deleat", "deleet"],
            "speak": ["speak", "peak", "spik", "tell", "say"]
        }
        for key, words in possible.items():
            for w in text.split():
                match = difflib.get_close_matches(w, words, n=1, cutoff=0.7)
                if match:
                    return key
        return None

    def find_layer_by_text(self, text):
        """
        Return canonical layer name matched by substring or fuzzy match against synonyms and layer names.
        Returns None if no plausible match.
        """
        from rapidfuzz import fuzz

        txt = text.lower()

        # 1) exact substring check for synonyms (fast, reliable)
        for canonical, syns in self.layer_synonyms.items():
            for syn in syns:
                if syn in txt:
                    return canonical

        # 2) substring check for canonical names (replace '_' with ' ')
        for layer in self.available_layers:
            if layer.replace('_', ' ') in txt:
                return layer

        # 3) fuzzy match against synonyms and canonical names
        candidates = []
        for layer in self.available_layers:
            # rank both canonical and its synonyms
            score_canonical = fuzz.ratio(txt, layer.replace('_', ' '))
            max_syn_score = 0
            for syn in self.layer_synonyms.get(layer, []):
                max_syn_score = max(max_syn_score, fuzz.ratio(txt, syn))
            candidates.append((layer, max(score_canonical, max_syn_score)))
        best_layer, best_score = max(candidates, key=lambda x: x[1])
        if best_score >= 50:  # tuned threshold: 50 allows some fuzzy tolerance but avoids random matches
            return best_layer
        return None
    
    def update_view(self):
        """Updates the viewport and refreshes the screen."""
        self.ax.set_xlim(self.locked_xlim)
        self.ax.set_ylim(self.locked_ylim)
        self.canvas.draw() # Forces a full refresh so the map appears

    # ---------- Input handling ----------
    def handle_text_input(self):
        self.process_command(self.input_field.text().lower())

    def process_command(self, text):
        text = text.lower().strip()
        print(f"[COMMAND] {text}")

        action = self.normalize_action(text)
        if not action:
            self.speak("Command not recognized.")
            return

        from rapidfuzz import fuzz

        # ----- OPEN -----
        if action == "open":
            # parse district name after the word 'open' (if present)
            parts = text.split('open', 1)
            if len(parts) > 1 and parts[1].strip():
                district_candidate = parts[1].strip()
                # verify district exists before setting current_district or speaking
                try:
                    districts = gpd.read_file(self.gpkg_path, layer='district_boundary')
                    mask = districts[districts['dtname'].str.lower() == district_candidate.lower()]
                    if mask.empty:
                        self.speak(f"{district_candidate} not found in data.")
                        return
                    # found: set and plot
                    self.current_district = district_candidate
                    self.active_layers = ['district_boundary']
                    # NEW: Calculate and lock the zoom bounds here
                    districts = gpd.read_file(self.gpkg_path, layer='district_boundary')
                    mask = districts[districts['dtname'].str.lower() == self.current_district.lower()]
                    if not mask.empty:
                        b = mask.total_bounds # [minx, miny, maxx, maxy]
                        # Store this to use for every plot update
                        self.locked_xlim = (b[0], b[2])
                        self.locked_ylim = (b[1], b[3])
                    self.speak(f"Showing district boundary of {self.current_district}")
                    self.load_district_data()
                except Exception as e:
                    print(f"Error reading district layer: {e}")
                    self.speak("Error accessing district data.")
            else:
                self.speak("Please say the district name after open.")
            return

        # ----- ADD -----
        if action == "add":
            # If no district open, prompt user to open one first
            if not self.current_district:
                self.speak("Please open a district first before adding layers.")
                return
            # find which layer the user meant
            layer = self.find_layer_by_text(text)
            if not layer:
                self.speak("No matching layer found to add.")
                return
            if layer in self.active_layers:
                self.speak(f"{layer.replace('_', ' ')} already active.")
                return
            self.active_layers.append(layer)
            self.speak(f"Added {layer.replace('_', ' ')}")
            self.load_district_data()
            return

        # ----- REMOVE / DELETE -----
        if action == "remove":
            if not self.active_layers:
                self.speak("No layers to remove.")
                return
            # find which layer user meant to remove
            layer = self.find_layer_by_text(text)
            # If fuzzy match fails, could default to removing last, but better to ask user
            if not layer:
                # try to infer closest among active_layers
                layer = max(self.active_layers, key=lambda l: fuzz.ratio(text, l))
            if layer not in self.active_layers:
                self.speak(f"{layer.replace('_', ' ')} is not active.")
                return
            self.active_layers.remove(layer)
            self.speak(f"Removed {layer.replace('_', ' ')}")
            self.plot_district()
            return

        # ----- SPEAK (active features) -----
        if action == "speak":
            if not self.active_layers:
                self.speak("No active features.")
                return
            formatted = ", ".join(name.replace("_", " ").title() for name in self.active_layers)
            self.speak(f"Active features: {formatted}")
            return

        # fallback
        self.speak("Command processed but no action taken.")

    def load_district_data(self):
        """Call this ONLY when a new district is opened or a layer is added."""
        if not self.current_district: return
        try:
            districts = gpd.read_file(self.gpkg_path, layer='district_boundary')
            self.mask = districts[districts['dtname'].str.lower() == self.current_district.lower()]
            
            self.feature_caches = {}
            self.ax.clear()
            self.ax.axis('off')

            for layer_name in self.active_layers:
                try:
                    gdf = gpd.read_file(self.gpkg_path, layer=layer_name)
                    if gdf.crs != self.mask.crs: 
                        gdf = gdf.to_crs(self.mask.crs)
                    
                    clipped = gpd.clip(gdf, self.mask)
                    if clipped.empty: continue

                    # 1. Geometry for Haptics
                    combined_geom = clipped.union_all() if hasattr(clipped, 'union_all') else clipped.unary_union
                    
                    if layer_name == 'district_boundary':
                        self.feature_caches[layer_name] = combined_geom.boundary.buffer(0.002)
                        clipped.plot(ax=self.ax, color='none', edgecolor='white', linewidth=4, zorder=10)
                        continue
                    else:
                        # Buffering for thin lines so they are "touchable"
                        self.feature_caches[layer_name] = combined_geom.buffer(0.0001) if layer_name in ['waterways', 'national_highways', 'state_highways'] else combined_geom

                    # 2. Texture/Visual Logic
                    conf = self.texture_configs.get(layer_name, {})
                    img_path = conf.get('path')
                    
                    if img_path:
                        # Draw image texture
                        img_raw = Image.open(img_path).convert("RGB")
                        img = np.array(img_raw)
                        
                        # Calculate extent based on mask bounds
                        b = self.mask.total_bounds
                        im = self.ax.imshow(img, extent=[b[0], b[2], b[1], b[3]], 
                                            aspect='equal', zorder=5)

                        # Create the Clip Path
                        visual_geom = combined_geom
                        if conf.get('buffer'):
                            visual_geom = visual_geom.buffer(conf.get('buffer'))

                        import matplotlib.path as mpath
                        from matplotlib.patches import PathPatch
                        
                        polys = visual_geom.geoms if hasattr(visual_geom, 'geoms') else [visual_geom]
                        path_data = []
                        for poly in polys:
                            if hasattr(poly, 'exterior'):
                                path_data.append(mpath.Path(np.array(poly.exterior.coords)))
                                for interior in poly.interiors:
                                    path_data.append(mpath.Path(np.array(interior.coords)))
                        
                        if path_data:
                            combined_path = mpath.Path.make_compound_path(*path_data)
                            patch = PathPatch(combined_path, transform=self.ax.transData)
                            im.set_clip_path(patch)
                    else:
                        # Fallback to solid color
                        color = self.colors.get(layer_name, 'white')
                        clipped.plot(ax=self.ax, color=color, linewidth=1, zorder=5)

                except Exception as e:
                    print(f"Layer {layer_name} error: {e}")

            # Reset view to whole district
            b = self.mask.total_bounds
            self.locked_xlim = (b[0], b[2])
            self.locked_ylim = (b[1], b[3])
            self.plot_district() # Apply the view
            
        except Exception as e:
            print(f"Load Error: {e}")

    # ---------- Map plotting ----------
    def plot_district(self):
        """Fast zoom/pan: only updates the viewport."""
        if not self.current_district: return
        
        self.ax.set_xlim(self.locked_xlim)
        self.ax.set_ylim(self.locked_ylim)
        
        # Reset vibration state for the new view
        self.last_state = None 
        self.canvas.draw_idle()

# ---------- Run ----------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MapWindow()
    w.show()
    sys.exit(app.exec())
