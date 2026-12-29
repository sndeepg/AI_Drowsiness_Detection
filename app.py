from flask import Flask,render_template,jsonify,request
import cv2,threading,time
from detector import DrowsinessDetector
from database import init_db,log_event,recent_events
from simulation import simulated_gps,emergency_message
from config import CAMERA_INDEX

app=Flask(__name__)
init_db()
running=False
demo=False
idx=0
cam=None
latest=None
frame_bytes=None
lock=threading.Lock()
last_risk=None
last_log=0
live_gps=None
det=DrowsinessDetector()

D=[
{"risk":"LOW","score":12,"ear":.30,"mar":.30,"eye_status":"OPEN","mouth_status":"NORMAL","head_status":"NORMAL","alert":"NORMAL"},
{"risk":"MEDIUM","score":38,"ear":.24,"mar":.34,"eye_status":"OPEN","mouth_status":"NORMAL","head_status":"MOVEMENT","alert":"VOICE WARNING"},
{"risk":"HIGH","score":68,"ear":.19,"mar":.67,"eye_status":"CLOSING","mouth_status":"YAWNING","head_status":"MOVEMENT","alert":"STRONG WARNING"},
{"risk":"CRITICAL","score":88,"ear":.16,"mar":.72,"eye_status":"CLOSED","mouth_status":"YAWNING","head_status":"MOVEMENT","alert":"CRITICAL ALERT"}]

def loop():
    global cam,latest,frame_bytes,running,idx,last_risk,last_log
    cam=cv2.VideoCapture(CAMERA_INDEX)
    while running:
        ok,f=cam.read()
        if not ok:
            time.sleep(.1);continue
        f=cv2.flip(f,1)
        if demo:
            latest=dict(D[idx%4]);idx+=1
            latest.update(face_detected=True,head_movement=.2 if latest["risk"]!="LOW" else 0,apfi=.55,calibration="DEMO")
            cv2.putText(f,"DEMO MODE - SIMULATED",(15,35),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2)
        else:
            f,latest=det.process(f)
        ok,b=cv2.imencode(".jpg",f)
        if ok:
            with lock:frame_bytes=b.tobytes()
        now=time.time();risk=latest.get("risk","LOW")
        if risk!=last_risk or (risk in ("HIGH","CRITICAL") and now-last_log>10):
            log_event(latest.get("ear",.3),latest.get("mar",.3),latest.get("head_movement",0),
                      latest.get("fatigue_score",0),risk,latest.get("alert","NORMAL"),
                      "SIMULATED" if risk=="CRITICAL" else "N/A")
            last_risk=risk;last_log=now
        time.sleep(.03)
    cam.release();cam=None

@app.route("/")
def home(): return render_template("index.html")

@app.post("/api/start")
def start():
    global running
    if not running:
        running=True
        threading.Thread(target=loop,daemon=True).start()
    return jsonify(running=running)

@app.post("/api/stop")
def stop():
    global running
    running=False
    return jsonify(running=running)

@app.post("/api/demo")
def toggle():
    global demo,idx
    demo=not demo;idx=0
    return jsonify(demo=demo)

@app.get("/api/status")
def status():
    return jsonify(**(latest or det.empty()),running=running,demo=demo,gps=live_gps or simulated_gps())

@app.post("/api/location")
def update_location():
    global live_gps
    data=request.get_json(silent=True) or {}
    try:
        latitude=float(data["latitude"])
        longitude=float(data["longitude"])
        accuracy=float(data.get("accuracy", 0))
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError("Coordinates are out of range")
    except (KeyError, TypeError, ValueError):
        return jsonify(ok=False,error="Invalid location coordinates"),400

    live_gps={
        "status":"LIVE DEVICE LOCATION",
        "latitude":round(latitude,6),
        "longitude":round(longitude,6),
        "accuracy":round(max(accuracy,0),1),
        "map_url":f"https://maps.google.com/?q={latitude:.6f},{longitude:.6f}",
    }
    return jsonify(ok=True,gps=live_gps)

@app.get("/api/history")
def history(): return jsonify(recent_events())

@app.get("/api/history/full")
def full_history(): return jsonify(recent_events(limit=None))

@app.post("/api/emergency")
def emergency():
    x=latest or det.empty()
    gps=live_gps or simulated_gps()
    sms=emergency_message(x.get("fatigue_score",0),x.get("risk","CRITICAL"))
    sms["message"]=sms["message"].rsplit("Location: ",1)[0]+"Location: "+gps["map_url"]
    return jsonify(gps=gps,sms=sms)

@app.get("/video_feed")
def video():
    def gen():
        while True:
            with lock:b=frame_bytes
            if b: yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+b+b"\r\n"
            time.sleep(.05)
    return app.response_class(gen(),mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__=="__main__":
    app.run(host="127.0.0.1",port=5000)
