# i-TAD — Interactive Touch Active Display
> AI-powered tactile GIS and disaster analysis platform enabling visually impaired users to independently explore maps, navigation systems, and satellite imagery through haptic feedback and voice interaction.

## Overview

Traditional Geospatial Information Systems (GIS) are heavily dependent on visual interfaces, making spatial analysis inaccessible for visually impaired users. **i-TAD (Interactive Touch Active Display)** bridges this gap by converting spatial information into tactile feedback and integrating voice-based interaction for independent exploration mainly for IAS officers.

### Challenges Addressed
- Lack of accessible spatial analysis tools
- High cognitive load in audio-only navigation
- Inaccessible disaster management systems
- Dependence on sighted assistance for map interpretation

i-TAD aims to enable **independent spatial understanding** through tactile and voice-based interaction.

The system enables users to:

- Explore district maps tactilely
- Navigate routes using haptic feedback
- Analyze pre- and post-disaster satellite imagery
- Identify roads, forests, rivers, and infrastructure
- Query contextual information through voice commands and LLM integration

Developed by **Team Sahaay**, i-TAD combines **AI, Computer Vision, GIS, Embedded Systems, and Haptics** into a unified accessibility-focused platform.

# Key Features

## Interactive Tactile GIS System
- Explore district boundaries, highways, forests, and rivers through haptic feedback
- QGIS-powered layered map visualization
- Voice-controlled district and feature selection

## Smart Navigation System
- Route optimization using:
  - Distance weighting
  - Toll booth minimization
- Real-time navigation support using OSM APIs
- Haptic route guidance

## Disaster Analysis Module
- Compare pre- and post-disaster satellite imagery
- Detect environmental and infrastructure changes
- Highlight disaster impact zones tactilely

## AI-Powered Feature Extraction
Semantic segmentation models for:
- Forest detection (UNet++)
- Road extraction (D-LinkNet)
- Water body segmentation (SegFormer)
- Disaster impact analysis (Siamese HRNet)

## Voice + LLM Integration
Users can:
- Open districts using voice commands
- Ask contextual queries like:
  - Population
  - Administrative details
  - Governance information

## Optimized Hardware Architecture
- ESP32-based communication system
- Improved haptic signal quality using low-pass filtering
- Enhanced tactile texture generation

# System Architecture

```text
Satellite Images / GIS Layers / Voice Input
                    │
                    ▼
        AI Feature Extraction Models
                    │
                    ▼
         QGIS Layer Processing Engine
                    │
                    ▼
      PyQt Interactive Visualization App
                    │
                    ▼
        ESP32 + Haptic Feedback Device
                    │
                    ▼
      Tactile Spatial Exploration Output
```

# Tech Stack

## AI / Machine Learning
- Python
- TensorFlow
- Keras
- OpenCV
- NumPy

## GIS & Mapping
- QGIS
- GeoJSON
- OpenStreetMap API

## Frontend / Interface
- PyQt
- Pygame (initial prototype)

## Hardware
- ESP32
- Haptic Feedback System
- Low-pass Filter Circuit Design

# Project Structure

```bash
i-TAD/
│
├── itad_final/
│   ├── models/                 # Trained segmentation models
│   ├── qgis_layers/            # GIS district layers
│   ├── templates/              # UI templates
│   ├── static/                 # Static assets
│   ├── uploads/                # User uploaded files
│   ├── navigation/             # Navigation logic
│   ├── disaster_analysis/      # Disaster comparison modules
│   ├── app.py                  # Main application entry point
│   └── requirements.txt
│
└── README.md
```

# Installation

## Clone the Repository

```bash
git clone https://github.com/teamsahaay/i-TAD.git
cd i-TAD/itad_final
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Application

```bash
python app.py
```

The application will launch locally.

# Major Improvements During Development

## Software Improvements
- Migrated from static PDF extraction → Dynamic QGIS layers
- Transitioned from Pygame → PyQt for performance optimization
- Unified multiple modules into a single integrated application

## Hardware Improvements
- Arduino → ESP32 migration
- Added low-pass filtering for cleaner haptic signals
- Improved tactile differentiation between map features

# Use Cases

- Accessible GIS systems
- Disaster management assistance
- Smart city accessibility
- Inclusive navigation systems
- Administrative spatial analysis
- Educational accessibility tools

# Contributors

Developed by **Team Sahaay**

# License

This project is developed for research, accessibility innovation, and academic purposes.

# Acknowledgements

Special thanks to:
- Open-source GIS community
- TensorFlow & OpenCV contributors
- QGIS developers
- Team Sahaay members
