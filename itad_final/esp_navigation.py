import sys
import os
import re
import threading
import requests
import numpy as np
import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt
import speech_recognition as sr
import pyttsx3
from matplotlib.backend_bases import MouseButton
from matplotlib.collections import LineCollection

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout,
    QPushButton, QLineEdit, QMessageBox
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PyQt6.QtCore import Qt, QEvent 

# =========================================
# MAIN WINDOW
# =========================================

class RouteUI(QMainWindow):

    def __init__(self):
        super().__init__()

        # --- 1. ESP & System Configuration ---
        self.esp_ip = "10.243.135.90"
        self.freq = 50
        self.duty_bright = 60
        self.duty_dark = 100
        self.last_state = None 
        self.G = None
        self.district_boundary = None

        self.setWindowTitle("Tamil Nadu Route Finder + ESP Control")
        self.setGeometry(200, 100, 1100, 800)
    
        # At the top of _init_, before creating fig/ax:
        import matplotlib as mpl
        mpl.rcParams['axes.facecolor'] = 'black'
        mpl.rcParams['figure.facecolor'] = 'black'
        mpl.rcParams['savefig.facecolor'] = 'black'

        # --- 2. Matplotlib Setup ---
        self.fig, self.ax = plt.subplots()
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setStyleSheet("background-color: black;")  # ✅ Add this

        # Enable multi-touch at the widget level
        self.canvas.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        # We need to override the event filter to catch raw touch signals
        self.canvas.installEventFilter(self)

        # Disable Matplotlib's internal event handling for these to prevent interference
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.canvas.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

        # Standard connects
        self.canvas.mpl_connect("scroll_event", self.on_zoom)
        self.canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        # ADD THIS: Triggers haptics the moment you touch/click, even before moving
        self.canvas.mpl_connect("button_press_event", self.on_mouse_move)

        # --- 3. TTS Setup ---
        self.tts = pyttsx3.init()
        self.tts.setProperty("rate", 160)
        self.tts.setProperty("volume", 1.0)
        
        # Ensure the "Pan" and "Zoom" states are off
        self.ax.set_navigate(False)
        self.last_mouse_pos = None

        # --- 4. Main Layout Structure ---
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central) # This is the ONLY main layout

        # A. TOP BAR (Input + Buttons)
        top_layout = QHBoxLayout()
        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("Open district OR Route from A to B...")
        self.text_btn = QPushButton("Find")
        self.voice_btn = QPushButton("Speak")
        
        self.text_btn.clicked.connect(self.process_text)
        self.voice_btn.clicked.connect(self.process_voice)

        top_layout.addWidget(self.input_box)
        top_layout.addWidget(self.text_btn)
        top_layout.addWidget(self.voice_btn)
        main_layout.addLayout(top_layout)

        # B. BODY (Map + Sidebar)
        body_layout = QHBoxLayout()
        body_layout.addWidget(self.canvas, stretch=9) # Map takes 90% space

        # C. SIDEBAR (Zoom Panel)
        right_btn_panel = QVBoxLayout()
        right_btn_panel.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_out_btn = QPushButton("-")
        self.reset_view_btn = QPushButton("Reset")

        btn_style = "padding: 15px; font-size: 20px; min-width: 50px; background-color: white; color: black;"
        for btn in [self.zoom_in_btn, self.zoom_out_btn, self.reset_view_btn]:
            btn.setStyleSheet(btn_style)

        self.zoom_in_btn.clicked.connect(lambda: self.manual_zoom(0.8))
        self.zoom_out_btn.clicked.connect(lambda: self.manual_zoom(1.25))
        self.reset_view_btn.clicked.connect(self.reset_view)

        right_btn_panel.addWidget(self.zoom_in_btn)
        right_btn_panel.addWidget(self.zoom_out_btn)
        right_btn_panel.addWidget(self.reset_view_btn)

        body_layout.addLayout(right_btn_panel)
        main_layout.addLayout(body_layout)

        self.set_dark_theme()
    
    def on_mouse_move(self, event):
        if event.button == 3:
            return

        if event.inaxes != self.ax or event.x is None or event.y is None:
            return

        try:
            buf_raw = self.canvas.renderer.buffer_rgba()
            img_array = np.asarray(buf_raw)
            h, w, _ = img_array.shape

            x_scale, y_scale = w / self.canvas.width(), h / self.canvas.height()
            ix = int(event.x * x_scale)
            iy = int(h - (event.y * y_scale))
            ix, iy = max(1, min(ix, w-2)), max(1, min(iy, h-2))

            # This removes noise from single "hot" pixels near anti-aliased edges
            patch = img_array[iy-1:iy+2, ix-1:ix+2, :3]  # 3x3 neighborhood, RGB only
            avg_pixel = patch.mean(axis=(0, 1))            # Average across 9 pixels

            # Anti-aliased edge pixels are typically 30-80, genuine white is 200+
            current_state = all(val > 220 for val in avg_pixel)

            if current_state != self.last_state:
                self.send_esp_request(current_state)
                self.last_state = current_state

        except Exception as e:
            print(f"Haptic Error: {e}")

    def on_zoom(self, event):
        # 1. Basic checks
        if event.xdata is None or event.ydata is None:
            return
            
        # 2. Set the zoom speed (1.1 is standard, 1.2 is faster)
        base_scale = 1.15 
        if event.button == 'up':
            scale_factor = 1 / base_scale
        elif event.button == 'down':
            scale_factor = base_scale
        else:
            scale_factor = 1

        # 3. Get current axis limits
        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()

        # 4. Calculate new limits centered on the cursor position
        new_width = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_height = (cur_ylim[1] - cur_ylim[0]) * scale_factor

        rel_x = (cur_xlim[1] - event.xdata) / (cur_xlim[1] - cur_xlim[0])
        rel_y = (cur_ylim[1] - event.ydata) / (cur_ylim[1] - cur_ylim[0])

        self.ax.set_xlim([event.xdata - new_width * (1 - rel_x), 
                         event.xdata + new_width * rel_x])
        self.ax.set_ylim([event.ydata - new_height * (1 - rel_y), 
                         event.ydata + new_height * rel_y])

        # 5. OPTIMIZATION: Use draw_idle() instead of draw()
        # This prevents the "lag build-up" by skipping intermediate frames
        self.canvas.draw_idle()
    
    def manual_zoom(self, scale_factor, focal_point=None):
        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()

        # If no focal point (buttons), use center. If touch, use midpoint.
        if focal_point is None:
            anchor_x = (cur_xlim[0] + cur_xlim[1]) / 2
            anchor_y = (cur_ylim[0] + cur_ylim[1]) / 2
        else:
            anchor_x, anchor_y = focal_point

        width = cur_xlim[1] - cur_xlim[0]
        height = cur_ylim[1] - cur_ylim[0]
        
        new_width = width * scale_factor
        new_height = height * scale_factor

        # Relative distance of anchor from edges
        rel_x = (anchor_x - cur_xlim[0]) / width
        rel_y = (anchor_y - cur_ylim[0]) / height

        self.ax.set_xlim([anchor_x - new_width * rel_x, 
                         anchor_x + new_width * (1 - rel_x)])
        self.ax.set_ylim([anchor_y - new_height * rel_y, 
                         anchor_y + new_height * (1 - rel_y)])
        
        self.canvas.draw_idle()

    def reset_view(self):
        """Resets the map to show the full district boundary."""
        if self.district_boundary is not None:
            self.ax.set_xlim(self.district_boundary.total_bounds[[0, 2]])
            self.ax.set_ylim(self.district_boundary.total_bounds[[1, 3]])
            self.canvas.draw_idle()

    def manual_pan(self, dx, dy):
        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()
        
        # Calculate how much one screen pixel is worth in map coordinates
        # We use a small multiplier to tune the 'speed' of the drag
        width = cur_xlim[1] - cur_xlim[0]
        height = cur_ylim[1] - cur_ylim[0]

        # Calculate movement relative to the widget size
        # We use -dx because moving finger right should move the 'camera' left
        units_per_pixel_x = width / self.canvas.width()
        units_per_pixel_y = height / self.canvas.height()
        
        # Move the limits based on the drag distance
        # dy is inverted because plot Y is bottom-up, screen Y is top-down
        shift_x = dx * units_per_pixel_x
        shift_y = dy * units_per_pixel_y
        
        self.ax.set_xlim([cur_xlim[0] - shift_x, cur_xlim[1] - shift_x])
        self.ax.set_ylim([cur_ylim[0] + shift_y, cur_ylim[1] + shift_y])
        self.canvas.draw_idle()
    
    def eventFilter(self, source, event):
        if not hasattr(self, 'canvas') or source is not self.canvas:
            return super().eventFilter(source, event)
        
        if event.type() in [QEvent.Type.TouchBegin, QEvent.Type.TouchUpdate, QEvent.Type.TouchEnd]:
            points = event.points()
            
            # TWO FINGERS: Allow Panning and Zooming
            if len(points) == 2:
                p1 = points[0].position()
                p2 = points[1].position()
                
                # Zoom Logic
                current_dist = np.hypot(p1.x() - p2.x(), p1.y() - p2.y())
                if hasattr(self, 'last_touch_dist') and self.last_touch_dist > 0:
                    scale = self.last_touch_dist / current_dist
                    self.manual_zoom(max(0.9, min(1.1, scale)))
                self.last_touch_dist = current_dist

                # Pan Logic
                center = (p1 + p2) / 2
                if hasattr(self, 'last_touch_center') and self.last_touch_center:
                    dx = center.x() - self.last_touch_center.x()
                    dy = center.y() - self.last_touch_center.y()
                    self.manual_pan(dx, dy)
                self.last_touch_center = center
                return True 
                
            # ONE FINGER: Stop tracking movement here! 
            # This prevents the "drag" from happening at the event level.
            elif len(points) == 1:
                self.last_touch_dist = 0
                self.last_touch_center = None
                # Do NOT return True here; let it pass to on_mouse_move for haptics
                
        return super().eventFilter(source, event)
    def send_esp_request(self, is_bright):
        duty = self.duty_bright if is_bright else self.duty_dark
        status = "ON " if is_bright else "OFF"
        url = f"http://{self.esp_ip}/set?freq={self.freq}&duty={duty}"
        
        # 1. Print the intent immediately (Single Line)
        print(f"SENDING: {status} | Freq: {self.freq} | Duty: {duty}")

        # 2. Run the actual network call in a background thread
        def background_call():
            try:
                requests.get(url, timeout=0.3)
            except requests.RequestException:
                # 3. This only prints if the ESP is unplugged or off-network
                print(f"⚠️  ESP Connection failed for: {status}")

        threading.Thread(target=background_call, daemon=True).start()

    # =========================================
    # DARK THEME
    # =========================================

    def set_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow { background-color: black; }
            QLineEdit {
                background-color: #111;
                color: white;
                border: 1px solid white;
                padding: 6px;
            }
            QPushButton {
                background-color: white;
                color: black;
                padding: 6px 12px;
                font-weight: bold;
            }
        """)
        self.fig.patch.set_facecolor("black")
        self.ax.set_facecolor("black")

    # =========================================
    # VOICE INPUT
    # =========================================
    def speak_async(self, text):
        """Speaks without freezing the UI and allows multiple commands in a row."""
        def speech_thread():
            try:
                # Initialize a NEW engine instance inside the thread
                # This prevents the 'Engine already started' error on the 2nd command
                temp_engine = pyttsx3.init()
                temp_engine.setProperty("rate", 155)
                temp_engine.setProperty("volume", 1.0)
                
                # Clean the text (remove underscores or weird OSM characters)
                clean_text = text.replace("_", " ").replace(";", " and ")
                
                print(f"VOICE START: {clean_text}")
                temp_engine.say(clean_text)
                temp_engine.runAndWait()
                # Stop and delete to free up the sound card for the next command
                temp_engine.stop() 
                del temp_engine 
            except Exception as e:
                print(f"Voice Error: {e}")

        # Launch the speech in the background
        threading.Thread(target=speech_thread, daemon=True).start()

    def process_voice(self):
        recognizer = sr.Recognizer()

        try:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = recognizer.record(source, duration=6)
            text = recognizer.recognize_google(audio).lower()
            self.input_box.setText(text)
            self.process_text()

        except sr.WaitTimeoutError:
            print("No speech detected.")
        except Exception as e:
            print("Voice error:", e)

    # =========================================
    # TEXT COMMAND PROCESSOR
    # =========================================

    def process_text(self):
        text = self.input_box.text().lower().strip()

        if text.startswith("open"):
            # Slice off the word 'open ' (first 5 chars) instead of replacing 
            # all instances of the word "open" which could break place names
            district = text[5:].replace("district", "").strip()
            self.open_district(district)

        elif "from" in text and "to" in text:
            match = re.search(r"from (.*?) to (.*)", text)
            if match:
                start = match.group(1).strip()
                end = match.group(2).strip()
                self.find_route(start, end)
        else:
            QMessageBox.warning(self, "Invalid Command", "Command not recognized.")

    # =========================================
    # OPEN DISTRICT
    # =========================================

    def open_district(self, district_name):
        graph_file = f"{district_name.lower()}_graph.graphml"
        
        # OSM usually responds better without the word "district" for urban areas
        district_query = f"{district_name}, Tamil Nadu, India"

        try:
            if os.path.exists(graph_file):
                print(f"Loading {district_name} from local file...")
                self.G = ox.load_graphml(graph_file)
            else:
                print(f"Downloading {district_name} from OpenStreetMap. This may take a few minutes for large cities...")
                self.G = ox.graph_from_place(district_query, network_type="drive")
                ox.save_graphml(self.G, graph_file)

            self.district_boundary = ox.geocode_to_gdf(district_query)

        except Exception as e:
            # Now we will actually see the real error!
            print(f"Detailed OSMnx Error: {e}")
            QMessageBox.critical(self, "Error", f"Failed to load {district_name}. See terminal for details.\nError: {str(e)}")
            return

        self.ax.clear()
        # In open_district(), after ax.clear():
        self.ax.clear()
        self.fig.patch.set_facecolor("black")
        self.fig.patch.set_alpha(1.0)
        self.ax.set_facecolor("black")
        self.ax.patch.set_facecolor("black")   
        self.ax.patch.set_alpha(1.0)           

        # Draw only boundary
        self.district_boundary.boundary.plot(
            ax=self.ax,
            edgecolor="white",
            linewidth=6
        )

        self.ax.set_axis_off()
        self.canvas.draw()

        self.tts.say(f"{district_name} opened")
        self.tts.runAndWait()

    # =========================================
    # HIGHWAY PENALTY
    # =========================================

    def penalized_weight(self, u, v, data):
        length = data.get("length", 1)
        highway = data.get("highway", "")

        if isinstance(highway, list):
            highway = highway[0]

        if highway in ["motorway", "trunk", "primary"]:
            penalty = 1
        elif highway in ["secondary", "tertiary"]:
            penalty = 2
        else:
            penalty = 10

        return length * penalty

    # =========================================
    # FIND ROUTE
    # =========================================

    def find_route(self, start_place, end_place):

        if self.G is None:
            QMessageBox.warning(self, "Error", "Open a district first.")
            return

        try:
            start_point = ox.geocode(start_place + ", Tamil Nadu, India")
            end_point = ox.geocode(end_place + ", Tamil Nadu, India")

            start_node = ox.distance.nearest_nodes(
                self.G, start_point[1], start_point[0]
            )
            end_node = ox.distance.nearest_nodes(
                self.G, end_point[1], end_point[0]
            )

            route = nx.shortest_path(
                self.G,
                start_node,
                end_node,
                weight=self.penalized_weight
            )

            # Extract road names
            road_names = []
            for u, v in zip(route[:-1], route[1:]):
                data = self.G.get_edge_data(u, v)
                if data and "name" in data[0]:
                    road_names.append(str(data[0]["name"]))

            road_names = list(dict.fromkeys(road_names))  # remove duplicates

            # Draw only boundary + route
            self.ax.clear()
            self.fig.patch.set_facecolor("black")
            self.ax.set_facecolor("black")

            # Draw district boundary
            self.district_boundary.boundary.plot(
                ax=self.ax,
                edgecolor="white",
                linewidth=6
            )

            # ===== FIXED: Get route coordinates in correct order =====
            # ===== Smooth alternating black/white pixels =====
            # Get route coordinates in correct order
            x = []
            y = []
            for node in route:
                node_data = self.G.nodes[node]
                x.append(node_data['x'])
                y.append(node_data['y'])

            # Interpolate many small points between route nodes
            import numpy as np
            from matplotlib.collections import LineCollection # Ensure this import is here

            x_interp = []
            y_interp = []

            for i in range(len(x) - 1):
                num_points = int(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]) / 0.0001)
                num_points = max(num_points, 1)
                x_points = np.linspace(x[i], x[i + 1], num_points)
                y_points = np.linspace(y[i], y[i + 1], num_points)
                x_interp.extend(x_points)
                y_interp.extend(y_points)

            # =========================================================
            # OPTIMIZED REPLACEMENT FOR THE "ALTERNATE PIXEL COLORS" LOOP
            # =========================================================
            segments = []
            colors = []
            
            for i in range(len(x_interp) - 1):
                # Create a segment between two points
                segments.append([(x_interp[i], y_interp[i]), (x_interp[i+1], y_interp[i+1])])
                
                # Assign alternating colors for haptic texture
                # (White = ON, Black = OFF)
                colors.append("white" if i % 2 == 0 else "black")

            # Create the collection
            lc = LineCollection(segments, colors=colors, linewidths=6, zorder=3, capstyle='round')
            
            # Add to axis as ONE single object
            self.ax.add_collection(lc)
            # =========================================================

            self.ax.set_axis_off()
            # Use draw_idle for smoother UI response
            self.canvas.draw_idle() 

            # Speak first few road names
            if road_names:
                speech = "Route includes " + ", ".join(road_names[:5])
                self.speak_async(speech)

        except Exception as e:
            QMessageBox.critical(self, "Routing Error", str(e))


# =========================================
# RUN
# =========================================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RouteUI()
    window.show()
    sys.exit(app.exec())