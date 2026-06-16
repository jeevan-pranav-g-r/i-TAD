import sys, json, os, threading, base64, requests
from io import BytesIO
import speech_recognition as sr
import pyttsx3
from groq import Groq
from PIL import Image
import networkx as nx
from shapely.geometry import shape
from PyQt6.QtCore import Qt, pyqtSlot, QObject, QTimer
from PyQt6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QWidget, QTextEdit, QLineEdit, QPushButton, QLabel, QFileDialog)
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWebChannel import QWebChannel
from PyQt6.QtGui import QGuiApplication, QColor

# --- ESP NETWORK SETUP ---
ESP_IP = "10.243.135.90"  # Update to your ESP's IP
ESP_FREQ = 50
DUTY_BRIGHT = 50
DUTY_DARK = 100

# --- CONFIG ---
GROQ_API_KEY = "ENTER YOUR API KEY" 
groq_client = Groq(api_key=GROQ_API_KEY)

TEXTURE_PATHS = [
    r"textures/i1.png", r"textures/i2.png",
    r"textures/i3.png", r"textures/i4.png",
]

class MapBridge(QObject):
    def __init__(self, parent):
        super().__init__()
        self.parent = parent

    @pyqtSlot(str)
    def districtClicked(self, props_json):
        self.parent.handle_click(json.loads(props_json))

class iTADApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("i-TAD: Haptic AI Explorer (Universal Sensing)")
        self.selected_district = "None"
        self.current_geo_data = None
        self.last_cmd = None 
        
        self.setStyleSheet("background-color: #000; color: #fff; font-family: 'Segoe UI', Arial;")
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        # --- HEADER BUTTONS ---
        btn_layout = QHBoxLayout()
        self.upload_btn = QPushButton("UPLOAD MAP")
        self.haptic_btn = QPushButton("GENERATE HAPTIC MAP")
        for b in [self.upload_btn, self.haptic_btn]:
            b.setStyleSheet("background: #fff; color: #000; padding: 12px; font-weight: bold; border-radius: 5px;")
        self.upload_btn.clicked.connect(self.select_file)
        self.haptic_btn.clicked.connect(self.apply_haptic_logic)
        btn_layout.addWidget(self.upload_btn)
        btn_layout.addWidget(self.haptic_btn)
        main_layout.addLayout(btn_layout)

        # --- BODY SPLIT (MAP & CHAT) ---
        split_layout = QHBoxLayout()
        
        # Left: Map Browser
        self.browser = QWebEngineView()
        self.browser.setHtml("<body style='background:#000; color:#444; display:flex; justify-content:center; align-items:center; height:100vh;'><h2>Upload GeoJSON to start</h2></body>")
        split_layout.addWidget(self.browser, stretch=7)

        # Right: Chat Pane
        chat_pane = QVBoxLayout()
        self.status_lbl = QLabel("System Ready")
        self.status_lbl.setStyleSheet("color: #fff; font-weight: bold;")
        
        self.history = QTextEdit()
        self.history.setReadOnly(True)
        self.history.setStyleSheet("background: #111; color: #eee; border: 1px solid #333; border-radius: 5px;")
        
        input_row = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText("Ask AI about this location...")
        self.input.returnPressed.connect(self.ask_ai)
        
        self.voice_btn = QPushButton("🎤")
        self.voice_btn.setFixedWidth(50)
        self.voice_btn.setStyleSheet("background: #fff; color: #000; font-weight: bold;")
        self.voice_btn.clicked.connect(self.start_voice_thread)
        
        input_row.addWidget(self.input)
        input_row.addWidget(self.voice_btn)

        chat_pane.addWidget(self.status_lbl)
        chat_pane.addWidget(self.history)
        chat_pane.addLayout(input_row)
        split_layout.addLayout(chat_pane, stretch=3)
        
        main_layout.addLayout(split_layout)

        # --- UNIVERSAL PIXEL SENSING TIMER ---
        self.sensor_timer = QTimer()
        self.sensor_timer.timeout.connect(self.sense_pixel)
        self.sensor_timer.start(50) # Check every 50ms

    # --- UNIVERSAL COLOR SENSING ---
    def sense_pixel(self):
        """Captures color at mouse position globally across the app window."""
        if not self.isActiveWindow(): return
        
        # Get mouse position relative to the screen
        global_pos = self.cursor().pos()
        screen = QGuiApplication.primaryScreen()
        
        # Capture 1x1 pixel image at cursor position
        pixmap = screen.grabWindow(0, global_pos.x(), global_pos.y(), 1, 1)
        image = pixmap.toImage()
        
        if not image.isNull():
            color = QColor(image.pixel(0, 0))
            r, g, b = color.red(), color.green(), color.blue()
            
            # Use your threshold logic to determine state
            is_bright = (r > 80 and g > 80 and b > 80)
            state = 'bright' if is_bright else 'dark'
            
            # Debounce: Only send if state changed
            if state != self.last_cmd:
                duty = DUTY_BRIGHT if is_bright else DUTY_DARK
                print(f"Pixel RGB: ({r}, {g}, {b}) -> Sending {state} (Duty: {duty})")
                
                # Create a local function to handle the web request
                def send_esp_command():
                    try:
                        url = f"http://{ESP_IP}/set?freq={ESP_FREQ}&duty={duty}"
                        requests.get(url, timeout=1)
                    except requests.RequestException:
                        print("⚠️ Connection to ESP failed.")
                
                # Run the request in a thread so it doesn't freeze the PyQt GUI
                threading.Thread(target=send_esp_command, daemon=True).start()
                
                self.last_cmd = state
                
    # --- AI & VOICE ---
    def start_voice_thread(self):
        self.voice_btn.setText("👂")
        threading.Thread(target=self.listen_to_user, daemon=True).start()

    def listen_to_user(self):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            try:
                r.adjust_for_ambient_noise(source)
                audio = r.listen(source, timeout=5)
                text = r.recognize_google(audio)
                self.input.setText(text)
                self.ask_ai()
            except: pass
            finally: self.voice_btn.setText("🎤")

    def ask_ai(self):
        query = self.input.text().strip()
        if not query: return
        self.history.append(f"<b style='color:#fff;'>You:</b> {query}")
        self.input.clear()
        
        context = f"The user is viewing a haptic map. Selected District: {self.selected_district}."
        def _call_llm():
            try:
                chat = groq_client.chat.completions.create(
                    messages=[{"role": "system", "content": context}, {"role": "user", "content": query}],
                    model="llama-3.1-8b-instant"
                )
                resp = chat.choices[0].message.content
                self.history.append(f"<b>Response:</b> {resp}")
                self.speak(resp)
            except Exception as e: self.history.append(f"Error: {e}")
        threading.Thread(target=_call_llm, daemon=True).start()

    def speak(self, text):
        def _run():
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        threading.Thread(target=_run, daemon=True).start()

    # --- MAP CORE ---
    def calculate_coloring(self):
        features = self.current_geo_data['features']
        geoms = [shape(f['geometry']) for f in features]
        G = nx.Graph()
        for i in range(len(geoms)):
            G.add_node(i)
            for j in range(i+1, len(geoms)):
                if geoms[i].intersects(geoms[j]): G.add_edge(i,j)
        coloring = nx.coloring.greedy_color(G, strategy="largest_first")
        for i, feat in enumerate(features):
            feat['properties']['color_id'] = coloring.get(i, 0) % 4

    def apply_haptic_logic(self):
        if not self.current_geo_data: return
        self.calculate_coloring()
        self.load_map(apply_textures=True)

    def select_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Map", "", "GeoJSON (*.json *.geojson)")
        if path:
            with open(path, 'r', encoding='utf-8') as f:
                self.current_geo_data = json.load(f)
                self.load_map(apply_textures=False)

    def load_map(self, apply_textures=False):
        self.channel = QWebChannel()
        self.bridge = MapBridge(self)
        self.channel.registerObject("pyBridge", self.bridge)
        self.browser.page().setWebChannel(self.channel)
        
        show_textures = "true" if apply_textures else "false"
        b64_list = []

        for p in TEXTURE_PATHS:
            try:
                with Image.open(p) as img:
                    buf = BytesIO()
                    # Increase from (100, 100) to (256, 256) or (512, 512) for better detail
                    img.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS).save(buf, format="JPEG")
                    b64_list.append(base64.b64encode(buf.getvalue()).decode())
            except Exception as e: 
                print(f"Texture error: {e}")
                b64_list.append("")

        html = f"""
        <html>
        <head>
            <link rel="stylesheet" href="https://unpkg.com/leaflet/dist/leaflet.css" />
            <script src="https://unpkg.com/leaflet/dist/leaflet.js"></script>
            <script src="qrc:///qtwebchannel/qwebchannel.js"></script>
            <style>
                body, #map {{ height:100vh; margin:0; background:#000; overflow: hidden; touch-action: none; }}
                .stable-ui {{ position: fixed; top: 10px; left: 10px; z-index: 9999; display: flex; flex-direction: column; gap: 5px; }}
                .zoom-btn {{ width: 50px; height: 50px; background: #222; color: #fff; border: 2px solid #fff; border-radius: 8px; font-size: 24px; cursor: pointer; }}
            </style>
        </head>
        <body>
            <div class="stable-ui">
                <button class="zoom-btn" onclick="map.zoomIn()">+</button>
                <button class="zoom-btn" onclick="map.zoomOut()">-</button>
            </div>
            <div id="map"></div>
            <script>
                // 1. Initialize map: Disable 1-finger drag, enable native 2-finger pinch zoom
                var map = L.map('map', {{ 
                    zoomControl: false, 
                    dragging: false, 
                    touchZoom: true, 
                    scrollWheelZoom: false, 
                    doubleClickZoom: false 
                }}).setView([11.1, 78.6], 7);
                
                var b64 = {json.dumps(b64_list)};
                
                // 2. Custom 2-Finger Drag Logic (Replaces the Double-Tap)
                var mapContainer = document.getElementById('map');
                
                mapContainer.addEventListener('touchstart', function(e) {{
                    if (e.touches.length >= 2) {{
                        map.dragging.enable(); // 2 or more fingers: unlock map for panning
                    }} else {{
                        map.dragging.disable(); // 1 finger: lock map for haptic feeling
                    }}
                }}, {{passive: true}});

                mapContainer.addEventListener('touchend', function(e) {{
                    if (e.touches.length < 2) {{
                        map.dragging.disable(); // Lock map when fingers are lifted
                    }}
                }}, {{passive: true}});

                // 3. Connect to Python and draw the GeoJSON map
                new QWebChannel(qt.webChannelTransport, function(ch) {{
                    var bridge = ch.objects.pyBridge;
                    var layer = L.geoJSON({json.dumps(self.current_geo_data)}, {{
                        style: function(f) {{
                            var cid = f.properties.color_id || 0;
                            return {show_textures} ? 
                                {{ fillOpacity: 1, color: '#fff', weight: 2, fillColor: 'url(#img'+cid+')' }} :
                                {{ color: '#0f0', weight: 1, fillOpacity: 0.1 }};
                        }},
                        onEachFeature: function(f, l) {{
                            l.on('click', function(e) {{ 
                                L.DomEvent.stopPropagation(e);
                                bridge.districtClicked(JSON.stringify(f.properties)); 
                            }});
                        }}
                    }}).addTo(map);
                    if ({show_textures}) map.fitBounds(layer.getBounds());
                }});

                // 4. Inject SVG textures
                var svg = document.querySelector('svg') || document.body.appendChild(document.createElementNS("http://www.w3.org/2000/svg", "svg"));
                var defs = svg.appendChild(document.createElementNS("http://www.w3.org/2000/svg", "defs"));
                b64.forEach((data, i) => {{
                    var p = document.createElementNS("http://www.w3.org/2000/svg", "pattern");
                    p.setAttribute("id", "img"+i); 
                    p.setAttribute("patternUnits", "userSpaceOnUse"); // Keep this for haptic consistency
                    
                    // INCREASE these values to make the texture "larger" on screen
                    p.setAttribute("width", "150"); 
                    p.setAttribute("height", "150");
                    
                    var img = document.createElementNS("http://www.w3.org/2000/svg", "image");
                    img.setAttributeNS("http://www.w3.org/1999/xlink", "href", "data:image/jpeg;base64,"+data);
                    
                    // Match the pattern size
                    img.setAttribute("width", "150"); 
                    img.setAttribute("height", "150");
                    img.setAttribute("preserveAspectRatio", "xMidYMid slice"); // Ensures it fills the square
                    
                    p.appendChild(img); 
                    defs.appendChild(p);
                }});
            </script>
        </body></html>"""
        self.browser.setHtml(html)

    def handle_click(self, props):
        self.selected_district = props.get('name') or props.get('DISTRICT') or "Unknown"
        self.status_lbl.setText(f"ACTIVE: {self.selected_district}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = iTADApp()
    win.showMaximized()
    sys.exit(app.exec())