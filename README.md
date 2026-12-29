# AI Driver Drowsiness Detection

Laptop/webcam academic prototype.

## Run
python -m venv venv
Windows: venv\\Scripts\\activate
pip install -r requirements.txt
python app.py

Open http://127.0.0.1:5000

Features:
- Webcam monitoring
- Face, eye and mouth detection
- Eye-openness/EAR-inspired metric
- Yawning heuristic
- Head movement indicator
- Fatigue Risk Score
- LOW/MEDIUM/HIGH/CRITICAL levels
- APFI-style calibration
- Flask dashboard
- SQLite history
- Demo mode
- GPS/SMS simulation

GPS and SMS are simulated in this no-hardware version.
This is not a safety-certified driving system.
