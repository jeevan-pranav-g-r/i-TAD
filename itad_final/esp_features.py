import sys
import subprocess
from PyQt6.QtWidgets import (
    QApplication, QWidget, QPushButton,
    QVBoxLayout, QLabel, QHBoxLayout
)
from PyQt6.QtCore import Qt


class MainUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("ESP Control Panel")
        self.resize(900, 600)

        main_layout = QVBoxLayout()

        # ---------- TITLE ----------
        title = QLabel("i-TAD")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 40px; font-weight: bold; padding: 30px;")

        # ---------- BUTTON AREA ----------
        button_layout = QVBoxLayout()
        button_layout.setSpacing(20)
        button_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        btn1 = QPushButton("3 Regions Mode")
        btn2 = QPushButton("LLM Mode")
        btn3 = QPushButton("District Display")
        btn4 = QPushButton("TUI")
        btn5 = QPushButton("Exit")

        buttons = [btn1, btn2, btn3, btn4, btn5]

        for b in buttons:
            b.setFixedSize(320, 65)
            b.setStyleSheet("""
                QPushButton {
                    background-color: white;
                    color: black;
                    font-size:18px;
                    border-radius:10px;
                    border: 2px solid #cccccc;
                }

                QPushButton:hover {
                    background-color: #f0f0f0;
                }

                QPushButton:pressed {
                    background-color: #e0e0e0;
                }
            """)
            button_layout.addWidget(b)

        main_layout.addWidget(title)
        main_layout.addSpacing(20)
        main_layout.addLayout(button_layout)
        main_layout.addStretch()

        self.setLayout(main_layout)
        
        # ---------- BUTTON ACTIONS ----------
        btn1.clicked.connect(lambda: subprocess.Popen([sys.executable, r"D:\itad_final\final_codes\esp_3regions.py"]))
        btn2.clicked.connect(lambda: subprocess.Popen([sys.executable, r"D:\itad_final\final_codes\esp_llm_final.py"]))
        btn3.clicked.connect(lambda: subprocess.Popen([sys.executable, r"D:\itad_final\final_codes\esp_districtdisplay.py"]))
        btn4.clicked.connect(lambda: subprocess.Popen([sys.executable, r"D:\itad_final\final_codes\esp_TUI.py"]))
        btn5.clicked.connect(self.close)


app = QApplication(sys.argv)
window = MainUI()
window.show()
sys.exit(app.exec())