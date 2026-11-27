
import os
import time
import threading

import cv2
from flask import Flask, Response, render_template, jsonify

app = Flask(__name__)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "test.mp4")
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

CONFIDENCE = 0.35
DETECT_EVERY = 5
FRAME_WIDTH = 800

# --------------------------------------------------
# GLOBAL VARIABLES
# --------------------------------------------------

model = None
model_lock = threading.Lock()
model_load_lock = threading.Lock()

live_video_count = 0
model_error = None


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

def load_model():
    global model, model_error

    if model is not None:
        return model

    with model_load_lock:
        if model is not None:
            return model

        try:
            from ultralytics import YOLO

            print("Loading YOLO model...")

            # Downloads yolov8n.pt automatically if not present
            model = YOLO("yolov8n.pt")

            print("YOLO model loaded successfully.")

        except Exception as e:
            model_error = str(e)
            print("YOLO loading error:", e)

    return model


# --------------------------------------------------
# VIDEO FRAME GENERATOR
# --------------------------------------------------

def generate_frames():
    global live_video_count

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("ERROR: Cannot open video:", VIDEO_PATH)
        cap.release()
        return

    frame_number = 0
    last_boxes = []
    detector = load_model()

    try:
        while True:

            success, frame = cap.read()

            # Restart video after reaching the end
            if not success:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = cap.read()

                if not success:
                    print("ERROR: Cannot read video frame.")
                    break

            # Resize frame
            height, width = frame.shape[:2]

            if width > FRAME_WIDTH:
                scale = FRAME_WIDTH / width
                new_height = int(height * scale)

                frame = cv2.resize(
                    frame,
                    (FRAME_WIDTH, new_height)
                )

            # Run YOLO every few frames
            if detector is not None and frame_number % DETECT_EVERY == 0:

                try:
                    with model_lock:
                        results = detector.predict(
                            frame,
                            classes=[0],
                            conf=CONFIDENCE,
                            imgsz=416,
                            device="cpu",
                            verbose=False
                        )

                    last_boxes = []

                    for box in results[0].boxes:
                        coordinates = box.xyxy[0].cpu().tolist()
                        last_boxes.append(
                            tuple(map(int, coordinates))
                        )

                    live_video_count = len(last_boxes)

                except Exception as e:
                    print("Detection error:", e)

            # Draw detection boxes
            for x1, y1, x2, y2 in last_boxes:

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Person",
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

            # Display live count
            cv2.rectangle(frame, (10, 10), (230, 55), (0, 0, 0), -1)

            cv2.putText(
                frame,
                f"People Count: {live_video_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Encode as JPEG
            ret, buffer = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 75]
            )

            if not ret:
                continue

            frame_bytes = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(frame_bytes)).encode()
                + b"\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )

            frame_number += 1

            # Reduce CPU usage
            time.sleep(0.03)

    finally:
        cap.release()
        print("Video capture released.")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# VIDEO STREAM ROUTE
# --------------------------------------------------

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# --------------------------------------------------
# DASHBOARD DATA
# --------------------------------------------------

@app.route("/dashboard_data")
def dashboard_data():

    return jsonify({
        "people_count": live_video_count,
        "status": "Online",
        "model_status": (
            "Loaded" if model is not None
            else "Not loaded"
        ),
        "model_error": model_error
    })


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health")
def health():

    return jsonify({
        "status": "healthy",
        "video_exists": os.path.isfile(VIDEO_PATH)
    })


# --------------------------------------------------
# RUN APP
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
        threaded=True
    )
