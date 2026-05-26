from flask import Flask, Response
from ultralytics import YOLO
from picamera2 import Picamera2
import cv2

app = Flask(__name__)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Setup camera
picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={"size": (1280, 720), "format": "RGB888"}
)

picam2.configure(config)
picam2.start()


def generate_frames():
    while True:
        # Capture frame from camera
        frame = picam2.capture_array()

        # ✅ Vertical flip (top ↕ bottom)
        frame = cv2.flip(frame, 0)

        # Run YOLO detection
        results = model(frame, imgsz=256)

        # Draw detections
        annotated = results[0].plot()

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', annotated)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        # Stream frame
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame_bytes + b'\r\n')


@app.route('/')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)