# AI-Based Workplace Safety Monitoring System

A web application that uses computer vision and deep learning to monitor workplace safety from a camera or uploaded video.

## Features

- PPE detection
- Machine safety monitoring
- Operator safety monitoring
- Real-time alerts
- Video upload and analysis
- Violation dashboard with reports and charts

## Tech Stack

- **Backend:** Python, Flask
- **Computer vision:** OpenCV, YOLOv8, CNN
- **Database:** MySQL
- **Frontend:** HTML, CSS, JavaScript, Bootstrap, Chart.js

## Setup

### Requirements

- Python 3.11
- MySQL Server

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/Sumayyaahammed/Workplace_Safety_Monitoring_System.git
   cd Workplace_Safety_Monitoring_System
   ```

2. Create and activate a virtual environment (Windows PowerShell):

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and fill in your own settings.

5. Create the database in MySQL and import `schema.sql`.

6. Create an admin account:

   ```bash
   python create_admin.py
   ```

7. Start the application:

   ```bash
   python app.py
   ```

8. Open the address shown in the terminal, usually `http://127.0.0.1:5000`.

## Project Structure

| Path | Purpose |
|------|---------|
| `app.py` | Flask application entry point |
| `monitor.py`, `monitor_service.py` | Live monitoring |
| `detector.py`, `rules.py` | Detection and safety rules |
| `video_analyzer.py`, `video_processor.py` | Uploaded video analysis |
| `violations.py`, `reports.py` | Violation records and reports |
| `models/` | Trained classifier models |
| `templates/`, `static/` | Web interface |
| `tests/` | Tests |

## Note

The YOLOv8 weight files are not included in this repository. Ultralytics can download the standard models when they are first loaded.