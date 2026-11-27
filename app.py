import time
from flask import Flask, Response, jsonify, render_template, request
import cv2
from ultralytics import YOLO

app = Flask(__name__)

# Load the smallest and fastest YOLO model
model = YOLO("yolov8n.pt")
VIDEO_PATH = "test.mp4"

live_video_count = 0

admin_state = {
    "scenario": "peak",        # "normal", "peak", or "critical"
}

THROTTLE_TIERS = {
    "normal": {"label": "Normal", "rate": 100, "status": "Normal"},
    "high": {"label": "High Crowd", "rate": 60, "status": "Throttled"},
    "critical": {"label": "Critical", "rate": 20, "status": "Throttled"},
    "hold": {"label": "Emergency", "rate": 0, "status": "Temporary Hold"},
}


def get_density_status(density_pct):
    if density_pct < 40:
        return "Low"
    if density_pct < 70:
        return "Moderate"
    if density_pct < 85:
        return "High"
    return "Critical"


def build_zones():
    """Build zone data: Zone A uses live YOLO count, other zones use demo values."""
    scenario = admin_state["scenario"]

    # Base demo counts for Zones B, C, D depending on selected demo scenario
    if scenario == "normal":
        b_count, c_count, d_count = 160, 210, 95
    elif scenario == "critical":
        b_count, c_count, d_count = 340, 480, 310
    else:
        b_count, c_count, d_count = 268, 455, 220
        
    zone_a_cap = 12
    zone_a_count = live_video_count

    raw_zones = [
        {"id": "Zone A", "name": "Entrance (Live CCTV)", "current": zone_a_count, "capacity": zone_a_cap},
        {"id": "Zone B", "name": "Museum (Demo)", "current": b_count, "capacity": 400},
        {"id": "Zone C", "name": "Main Hall (Demo)", "current": c_count, "capacity": 500},
        {"id": "Zone D", "name": "Exit (Demo)", "current": d_count, "capacity": 250},
    ]

    zones = []
    for z in raw_zones:
        density = min(100, round((z["current"] / z["capacity"]) * 100))
        zones.append({
            "id": z["id"],
            "name": z["name"],
            "current": z["current"],
            "capacity": z["capacity"],
            "density": density,
            "status": get_density_status(density),
        })
    return zones


def generate_frames():
    """Read frames from test.mp4, detect persons, draw boxes, and stream as video."""
    global live_video_count

    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_number = 0
    last_boxes = []

    try:
        while True:
            success, frame = cap.read()

            # Loop video when it finishes
            if not success:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            # Resize large frames so CPU streaming stays smooth
            height, width = frame.shape[:2]
            if width > 800:
                scale = 800 / width
                frame = cv2.resize(frame, (800, int(height * scale)))

            # Run YOLO every 4th frame for smooth playback on CPU
            if frame_number % 4 == 0:
                results = model(frame, classes=[0], conf=0.35, imgsz=416, verbose=False)
                last_boxes = [tuple(map(int, box.xyxy[0])) for box in results[0].boxes]
                live_video_count = len(last_boxes)
            else:
                time.sleep(0.05)

            frame_number += 1

            # Draw green bounding box for each person
            for x1, y1, x2, y2 in last_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    "Person",
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
                    (0, 255, 0),
                    2,
                )

            ret, buffer = cv2.imencode(".jpg", frame)
            if not ret:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode()
                + frame_bytes
                + b"\r\n"
            )
    finally:
        cap.release()


############################################################################################################

@app.route("/")
def index():
    """Render the Admin Crowd Management Dashboard."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """Live MJPEG video stream with YOLO person detection."""
    response = Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


@app.route("/dashboard_data")
def dashboard_data():
    """Return all live + demo Admin metrics as JSON."""
    zones = build_zones()

    # Overall capacity is the average density across all zones (or site total)
    total_visitors = sum(z["current"] for z in zones) + 3800  # demo daily visitor base
    overall_capacity = round(sum(z["density"] for z in zones) / len(zones))
    overall_status = get_density_status(overall_capacity)

    # Find the most crowded zone for alerts & peak detection
    busiest_zone = max(zones, key=lambda z: z["density"])
    max_density = busiest_zone["density"]

    # Decide entry status automatically based on busiest zone
    if max_density >= 95:
        active_tier = "hold"
    elif max_density >= 85:
        active_tier = "critical"
    elif max_density >= 70:
        active_tier = "high"
    else:
        active_tier = "normal"

    tier_info = THROTTLE_TIERS[active_tier]

    # Simple wait-time formula: demo queue / processing rate
    demo_queue = max(20, round(overall_capacity * 2.2))
    processing_rate = max(tier_info["rate"], 10)  # people/min (avoid divide by 0)
    estimated_wait_min = 0 if tier_info["rate"] == 0 else max(5, round((demo_queue / processing_rate) * 15))
    if tier_info["rate"] == 0:
        estimated_wait_min = 60  # Temporary hold estimate

    # Build Alert, Recommendation, and Peak Prediction text
    if max_density >= 85:
        alert_text = f"ALERT: {busiest_zone['id']} ({busiest_zone['name']}) reached {max_density}%!"
        recommended_action = "Reduce entry by 30% and redirect visitors to less crowded zones."
        prediction_text = f"Peak Prediction: {busiest_zone['id']} is in Critical state. Outside queue may build up in 10-15 min."
    elif max_density >= 70:
        alert_text = f"WARNING: {busiest_zone['id']} ({busiest_zone['name']}) is at {max_density}%."
        recommended_action = "Throttle gate entry to 60 people/min and monitor queue."
        prediction_text = f"Peak Prediction: Crowd rising — {busiest_zone['id']} may reach critical level in ~15 min."
    else:
        alert_text = "All zones are operating safely within normal capacity."
        recommended_action = "Keep entry open at normal flow (100 people/min)."
        prediction_text = "Peak Prediction: Crowd flow is stable. No congestion expected in the next 30 min."

    return jsonify({
        "live_video_count": live_video_count,
        "total_visitors": total_visitors,
        "overall_capacity": overall_capacity,
        "overall_status": overall_status,
        "estimated_wait_min": estimated_wait_min,
        "entry_status": tier_info["status"],
        "entry_tier": active_tier,
        "entry_tier_label": tier_info["label"],
        "entry_rate": tier_info["rate"],
        "scenario": admin_state["scenario"],
        "zones": zones,
        "alert_text": alert_text,
        "recommended_action": recommended_action,
        "prediction_text": prediction_text,
        "max_density": max_density,
    })


@app.route("/set_scenario", methods=["POST"])
def set_scenario():
    """Switch demo crowd level (normal / peak / critical) for presentation testing."""
    data = request.get_json(silent=True) or {}
    scenario = data.get("scenario")
    if scenario in ("normal", "peak", "critical"):
        admin_state["scenario"] = scenario
    return jsonify({"ok": True, "scenario": admin_state["scenario"]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)    
