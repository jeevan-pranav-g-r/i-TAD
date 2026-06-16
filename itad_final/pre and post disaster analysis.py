import sys, os, cv2, torch, gc
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torchvision import models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import SegformerForSemanticSegmentation
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QPushButton, QLabel, QFileDialog, QProgressBar, QStackedWidget)
from PyQt6.QtGui import QPixmap, QImage, QKeyEvent, QPainter, QBrush, QColor
from PyQt6.QtCore import Qt, QThread, pyqtSignal

# ============================================================
# CONFIGURATION
# ============================================================
IMG_SIZE = 512
DEVICE = torch.device("cpu")
MODEL_PATHS = {
    "hrnet": r"models\siamese_hrnet.pth",
    "unetpp": r"models\best_unetpp_effnetb4_final.pth",
    "water_dir": r"models\final_water_model",
    "dlinknet": r"models\best_dlinknet_model.pth"
}

# --- TEXTURE MAPPINGS ---
TEXTURE_PATHS = {
    6: r"D:\itad_final\textures\i6.png",  # WATER
    5: r"D:\itad_final\textures\i3.png",  # WOODLAND/FOREST
    4: r"D:\itad_final\textures\i2.png",  # ROAD
    1: r"D:\itad_final\textures\i5.png",  # NO DAMAGE (BUILDING)
    2: r"D:\itad_final\textures\i1.png",  # MINOR (BUILDING)
    3: r"D:\itad_final\textures\i1.png",  # MAJOR (BUILDING)
    7: r"D:\itad_final\textures\i1.png",  # DESTROYED (BUILDING)
}

# Fallback colors if images are missing
COLORS = {0: (0, 0, 0), 1: (0, 255, 0), 2: (255, 255, 0), 3: (255, 165, 0), 
          7: (255, 0, 0), 4: (128, 128, 128), 5: (0, 100, 0), 6: (0, 0, 139)}

# ============================================================
# MODEL ARCHITECTURES (SiameseHRNet & DLinknet34)
# ============================================================

class SiameseHRNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        base = smp.Unet(encoder_name="tu-hrnet_w18_small", encoder_weights=None, in_channels=3, classes=num_classes)
        self.encoder, self.decoder, self.segmentation_head = base.encoder, base.decoder, base.segmentation_head
    def forward(self, pre, post):
        f1 = self.encoder(pre); f2 = self.encoder(post)
        fused = [torch.abs(f2_i - f1_i) for f1_i, f2_i in zip(f1, f2)]
        return self.segmentation_head(self.decoder(fused))

class DLinknet34(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        resnet = models.resnet34(weights=None)
        self.first = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        self.dblock = nn.Sequential(nn.Conv2d(512, 512, 3, padding=1, dilation=1), nn.ReLU(True),
                                    nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(True),
                                    nn.Conv2d(512, 512, 3, padding=4, dilation=4), nn.ReLU(True))
        self.up5 = nn.Sequential(nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1), nn.ReLU(True))
        self.up4 = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.ReLU(True))
        self.up3 = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(True))
        self.up2 = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(True))
        self.up1 = nn.Sequential(nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(True))
        self.final = nn.Conv2d(16, num_classes, 1)
    def forward(self, x):
        x = self.first(x); x1 = self.layer1(x); x2 = self.layer2(x1); x3 = self.layer3(x2); x4 = self.layer4(x3)
        x = self.dblock(x4); x = self.up5(x); x = self.up4(x); x = self.up3(x); x = self.up2(x); x = self.up1(x)
        return self.final(x)

# ============================================================
# Helper: robust state-dict loader (handles dict wrappers and prefixes)
# ============================================================
def load_state_dict_robust(model, path, map_location=DEVICE, strict=False, prefix_replace=None):
    """
    Load checkpoints that might be saved as {'state_dict': ...} or have 'module.' prefixes, etc.
    prefix_replace is list of (old, new) to apply to keys.
    """
    sd = torch.load(path, map_location=map_location)
    # if checkpoint wraps state dict under common keys
    if isinstance(sd, dict) and ('state_dict' in sd or 'model_state_dict' in sd):
        sd = sd.get('state_dict', sd.get('model_state_dict', sd))
    # if sd is nested e.g. saved with extra metadata, try to find the dict
    if not isinstance(sd, dict):
        raise RuntimeError(f"Unexpected checkpoint format for {path}")

    # flatten if it contains 'model' key
    if 'model' in sd and isinstance(sd['model'], dict) and len(sd['model']) > 0:
        sd = sd['model']

    # unify key names: remove common prefixes like 'module.' or 'base_model.' unless model keys need them
    new_sd = {}
    for k, v in sd.items():
        new_k = k
        # remove common prefixes
        for p in ('module.', 'base_model.', 'model.'):
            if new_k.startswith(p):
                new_k = new_k[len(p):]
        # apply any custom replacements
        if prefix_replace:
            for old, new in prefix_replace:
                if new_k.startswith(old):
                    new_k = new_k.replace(old, new, 1)
        new_sd[new_k] = v

    # attempt load
    model.load_state_dict(new_sd, strict=strict)
    return model

# ============================================================
# BACKGROUND WORKER (load models, run inference)
# ============================================================
class AnalysisWorker(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(np.ndarray, np.ndarray)

    def __init__(self, pre_path, post_path):
        super().__init__()
        self.pre_path, self.post_path = pre_path, post_path

    def run(self):
        # Preprocessing transform (ImageNet normalization)
        def prep(p):
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            transform = A.Compose([
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
            return transform(image=img)["image"].unsqueeze(0).to(DEVICE)

        pre_t = prep(self.pre_path)
        post_t = prep(self.post_path)

        pre_m = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        post_m = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        with torch.no_grad():
            # ------------------
            # 1) Roads (DLinkNet)
            # ------------------
            self.progress.emit(10, "Loading DLinkNet (roads)...")
            m = DLinknet34(num_classes=1).to(DEVICE)
            try:
                load_state_dict_robust(m, MODEL_PATHS['dlinknet'], map_location=DEVICE, strict=False)
            except Exception as e:
                # fallback: try direct load if the helper failed
                sd = torch.load(MODEL_PATHS['dlinknet'], map_location=DEVICE)
                if isinstance(sd, dict) and 'state_dict' in sd:
                    sd = sd['state_dict']
                # strip 'module.' if present
                sd_clean = {k.replace('module.', ''): v for k, v in sd.items()}
                m.load_state_dict(sd_clean, strict=False)
            m.eval()
            out_pre = m(pre_t)   # shape (1,1,H,W)
            out_post = m(post_t)
            road_pre = (torch.sigmoid(out_pre) > 0.5).squeeze().cpu().numpy()
            road_post = (torch.sigmoid(out_post) > 0.5).squeeze().cpu().numpy()
            # clean up
            del m, out_pre, out_post; gc.collect()

            # ------------------
            # 2) Landcover (Unet++)
            # ------------------
            self.progress.emit(30, "Loading Unet++ (landcover)...")
            m = smp.UnetPlusPlus(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=5).to(DEVICE)
            try:
                load_state_dict_robust(m, MODEL_PATHS['unetpp'], map_location=DEVICE, strict=False)
            except Exception:
                sd = torch.load(MODEL_PATHS['unetpp'], map_location=DEVICE)
                if isinstance(sd, dict) and 'state_dict' in sd:
                    sd = sd['state_dict']
                sd_clean = {k.replace('module.', ''): v for k, v in sd.items()}
                m.load_state_dict(sd_clean, strict=False)
            m.eval()
            pred_pre = torch.argmax(m(pre_t), dim=1).squeeze().cpu().numpy()
            pred_post = torch.argmax(m(post_t), dim=1).squeeze().cpu().numpy()
            # NOTE: ensure class index for woodland matches training (here assumed == 2)
            woodland_pre = (pred_pre == 2)
            woodland_post = (pred_post == 2)
            del m, pred_pre, pred_post; gc.collect()

            # ------------------
            # 3) Water (Segformer)
            # ------------------
            self.progress.emit(50, "Loading Segformer (water)...")
            m = SegformerForSemanticSegmentation.from_pretrained(MODEL_PATHS['water_dir'], local_files_only=True).to(DEVICE)
            m.eval()
            # upsample logits with explicit bilinear mode
            w_pre_logits = F.interpolate(m(pre_t).logits, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            w_post_logits = F.interpolate(m(post_t).logits, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            water_pre = (torch.argmax(w_pre_logits, dim=1) == 1).squeeze().cpu().numpy()
            water_post = (torch.argmax(w_post_logits, dim=1) == 1).squeeze().cpu().numpy()
            del m, w_pre_logits, w_post_logits; gc.collect()

            # ------------------
            # 4) Damage (Siamese HRNet) - only used for post
            # ------------------
            self.progress.emit(70, "Loading HRNet (damage)...")
            m = SiameseHRNet(num_classes=5).to(DEVICE)
            sd = torch.load(MODEL_PATHS['hrnet'], map_location=DEVICE)
            # clean common prefixes like in your Kaggle code
            # convert keys like 'head.' -> 'segmentation_head.' if present
            try:
                new_sd = {}
                # if sd wraps under state_dict
                if isinstance(sd, dict) and ('state_dict' in sd or 'model_state_dict' in sd):
                    sd = sd.get('state_dict', sd.get('model_state_dict', sd))
                for k, v in sd.items():
                    nk = k.replace('base_model.', '').replace('module.', '').replace('head.', 'segmentation_head.')
                    new_sd[nk] = v
                m.load_state_dict(new_sd, strict=False)
            except Exception:
                # fallback: try robust loader
                try:
                    load_state_dict_robust(m, MODEL_PATHS['hrnet'], map_location=DEVICE, strict=False,
                                           prefix_replace=[('head.', 'segmentation_head.')])
                except Exception as e:
                    # last resort, try direct load ignoring prefix issues
                    try:
                        sd2 = torch.load(MODEL_PATHS['hrnet'], map_location=DEVICE)
                        if isinstance(sd2, dict) and 'state_dict' in sd2:
                            sd2 = sd2['state_dict']
                        sd2 = {k.replace('module.', '').replace('base_model.', ''): v for k, v in sd2.items()}
                        m.load_state_dict(sd2, strict=False)
                    except Exception as e2:
                        raise RuntimeError(f"Failed to load HRNet checkpoint: {e2}")

            m.eval()
            dmg_logits = m(pre_t, post_t)  # shape (1, C, H, W)
            dmg_pred = torch.argmax(dmg_logits, dim=1).squeeze().cpu().numpy()
            del m, sd, dmg_logits, new_sd; gc.collect()

        # ------------------
        # PRE MASK (sequential deterministic assignments)
        # ------------------
        pre_m[woodland_pre] = 5
        pre_m[water_pre] = 6
        pre_m[road_pre] = 4

        # ------------------
        # POST MASK (Kaggle-priority stacking: base layers then damage overwrites)
        # ------------------
        post_m[:] = 0  # background baseline
        post_m[woodland_post] = 5
        post_m[water_post] = 6
        post_m[road_post] = 4

        # Damage classes overwrite everything below (1..4 in HRNet -> mapped to target mask values)
        # mapping hrnet==1 -> no damage(1), hrnet==2 -> minor(2), hrnet==3 -> major(3), hrnet==4 -> destroyed(7)
        post_m[dmg_pred == 1] = 1
        post_m[dmg_pred == 2] = 2
        post_m[dmg_pred == 3] = 3
        post_m[dmg_pred == 4] = 7

        # finished
        self.finished.emit(pre_m.astype(np.uint8), post_m.astype(np.uint8))

# ============================================================
# APP LOGIC
# ============================================================

class DisasterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setStyleSheet("QMainWindow { background-color: black; } QWidget { background-color: black; color: white; }")
        self.pre_path = self.post_path = None
        self.pre_pixmap = self.post_pixmap = None
        self.is_showing_post = False
        
        # Load Textures into memory as NumPy arrays
        self.loaded_textures = self.load_textures()

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.init_upload_screen()
        self.init_loading_screen()
        self.init_result_screen()
        self.showFullScreen()

    def load_textures(self):
        textures = {}
        for class_id, path in TEXTURE_PATHS.items():
            if os.path.exists(path):
                img = cv2.imread(path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                textures[class_id] = img
            else:
                print(f"Warning: Texture not found {path}")
                # Create solid color fallback array
                fallback = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                fallback[:] = COLORS.get(class_id, (255, 255, 255))
                textures[class_id] = fallback
        return textures

    def mask_to_pix(self, mask):
        """
        Converts the class mask (0-7) into a textured image using the haptic image assets.
        """
        h, w = mask.shape
        # Initialize as black background
        final_img = np.zeros((h, w, 3), dtype=np.uint8)

        # Loop through classes and apply textures where mask matches
        for class_id, tex_img in self.loaded_textures.items():
            # Boolean index where model predicted this class
            region = (mask == class_id)
            if np.any(region):
                final_img[region] = tex_img[region]

        # Convert NumPy to QImage
        q = QImage(final_img.data, w, h, w * 3, QImage.Format.Format_RGB888)
        screen_geo = QApplication.primaryScreen().size()
        return QPixmap.fromImage(q).scaled(screen_geo.height() - 100, screen_geo.height() - 100, 
                                          Qt.AspectRatioMode.KeepAspectRatio, 
                                          Qt.TransformationMode.SmoothTransformation)

    def init_upload_screen(self):
        page = QWidget(); lay = QVBoxLayout(page); lay.setSpacing(20); lay.setContentsMargins(100, 100, 100, 100)
        title = QLabel("POST DISASTER ASSESSMENT"); title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 40px; font-weight: bold; margin-bottom: 20px;")
        lay.addWidget(title)
        
        style = "QPushButton { background-color: white; color: black; font-weight: bold; font-size: 20px; border-radius: 10px; }"
        self.btn_pre = QPushButton("UPLOAD PRE-DISASTER IMAGE")
        self.btn_post = QPushButton("UPLOAD POST-DISASTER IMAGE")
        self.btn_go = QPushButton("START HAPTIC VISUALIZATION"); self.btn_go.setEnabled(False)
        self.btn_exit = QPushButton("EXIT")

        for b in [self.btn_pre, self.btn_post, self.btn_go, self.btn_exit]:
            b.setFixedHeight(80); b.setStyleSheet(style); lay.addWidget(b)

        self.btn_pre.clicked.connect(lambda: self.pick(True))
        self.btn_post.clicked.connect(lambda: self.pick(False))
        self.btn_go.clicked.connect(self.run_process)
        self.btn_exit.clicked.connect(self.close)
        self.stack.addWidget(page)

    def init_loading_screen(self):
        page = QWidget(); lay = QVBoxLayout(page); lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pbar = QProgressBar(); self.pbar.setFixedWidth(600)
        self.pbar.setStyleSheet("QProgressBar { border: 2px solid white; border-radius: 5px; text-align: center; } QProgressBar::chunk { background-color: white; }")
        self.status = QLabel("Initializing Models..."); self.status.setStyleSheet("font-size: 24px; color: white;")
        lay.addWidget(self.status); lay.addWidget(self.pbar)
        self.stack.addWidget(page)

    def init_result_screen(self):
        page = QWidget(); lay = QVBoxLayout(page); lay.setContentsMargins(0,0,0,0)
        self.display = QLabel(); self.display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info = QLabel("PRE-DISASTER HAPTIC MAP [Tap 'S' to Toggle | 'Esc' to Menu]"); self.info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info.setStyleSheet("font-size: 18px; padding: 15px; background: #222; color: white;")
        lay.addWidget(self.display); lay.addWidget(self.info)
        self.stack.addWidget(page)

    def pick(self, is_pre):
        f, _ = QFileDialog.getOpenFileName(self, "Select Satellite Image", "", "Images (*.png *.jpg)")
        if f:
            if is_pre: self.pre_path = f; self.btn_pre.setText("PRE-IMAGE LOADED")
            else: self.post_path = f; self.btn_post.setText("POST-IMAGE LOADED")
            if self.pre_path and self.post_path: self.btn_go.setEnabled(True)

    def run_process(self):
        self.stack.setCurrentIndex(1)
        self.worker = AnalysisWorker(self.pre_path, self.post_path)
        self.worker.progress.connect(self.on_prog)
        self.worker.finished.connect(self.on_done)
        self.worker.start()

    def on_prog(self, v, t):
        self.pbar.setValue(v); self.status.setText(t)

    def on_done(self, pre_mask, post_mask):
        self.pre_pixmap = self.mask_to_pix(pre_mask)
        self.post_pixmap = self.mask_to_pix(post_mask)
        self.display.setPixmap(self.pre_pixmap)
        self.stack.setCurrentIndex(2)

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key.Key_Escape:
            self.stack.setCurrentIndex(0)
        if self.stack.currentIndex() == 2 and event.key() == Qt.Key.Key_S:
            self.is_showing_post = not self.is_showing_post
            self.display.setPixmap(self.post_pixmap if self.is_showing_post else self.pre_pixmap)
            self.info.setText(f"{'POST' if self.is_showing_post else 'PRE'}-DISASTER HAPTIC MAP [Tap 'S' to Toggle | 'Esc' to Menu]")

# ============================================================
# Run app
# ============================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    ex = DisasterApp(); ex.show()
    sys.exit(app.exec())