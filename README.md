# Workplace Safety Monitoring System

AI-assisted Flask workplace monitoring system with camera and zone management,
YOLOv8 detection, MySQL storage, violation tracking, live alerts, and reports.

## Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
mysql -u root -p < schema.sql
python create_admin.py
python app.py
```

Set a unique `SECRET_KEY` and MySQL credentials in `.env` before running.

## Live camera PPE and wrist checks

`python monitor.py` uses `models\ppe.pt` for PPE detections when that file is
present. The model must include `person`, `helmet`, and `vest` classes; the
optional `gloves` and `apron` classes are also supported. Set `PPE_MODEL_PATH`
in `.env` to use a model at another path. Without compatible PPE weights, the
monitor continues with the general `yolov8n.pt` model and prints a warning;
PPE checks are disabled rather than reporting false missing-PPE violations.

Wrist-in-Danger-zone checks require a pose model at
`models\yolov8n-pose.pt`. Set `POSE_MODEL_PATH` in `.env` to change its path.
Without that file, zone and available PPE checks continue and wrist checks are
disabled with a warning. Danger-zone checks use wrist keypoints; they do not
yet verify machine activity.
