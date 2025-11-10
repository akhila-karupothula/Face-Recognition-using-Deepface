import os
import cv2
import numpy as np
import logging
import sys
import atexit
from flask import Flask, render_template, Response
from deepface import DeepFace

# Suppress DeepFace logs
logging.getLogger("deepface").setLevel(logging.ERROR)

app = Flask(__name__)

# Dataset path
dataset_path = "C:/Users/pooji/OneDrive/Desktop/FACERECOGNITION/Dataset"

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Use DeepFace's built-in face detector
detector_backend = "retinaface"

# Function to suppress DeepFace prints
def silent_deepface_find(face, dataset_path):
    temp_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')  # Suppress prints
    results = DeepFace.find(
        face, dataset_path, model_name="ArcFace",
        detector_backend=detector_backend, enforce_detection=False
    )
    sys.stdout = temp_stdout  # Restore stdout
    return results

frame_count = 0

def generate_frames():
    global frame_count
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        if frame_count % 2 == 0:  # Process every 2nd frame to optimize performance
            continue

        # Detect multiple faces in the frame
        faces = DeepFace.extract_faces(frame, detector_backend=detector_backend, enforce_detection=False)

        for face in faces:
            x, y, w, h = face["facial_area"]["x"], face["facial_area"]["y"], face["facial_area"]["w"], face["facial_area"]["h"]
            face_frame = frame[y:y + h, x:x + w]
            face_rgb = cv2.cvtColor(face_frame, cv2.COLOR_BGR2RGB)

            match_name = "Unknown"
            match_color = (0, 0, 255)  # Default red for unrecognized faces

            # Use DeepFace.find() silently
            results = silent_deepface_find(face_rgb, dataset_path)

            if len(results) > 0 and len(results[0]) > 0:
                # Extract name and remove "aug_" if present
                detected_name = os.path.splitext(os.path.basename(results[0]['identity'][0]))[0]
                match_name = detected_name.replace("aug_", "", 1) if detected_name.startswith("aug_") else detected_name
                match_color = (0, 255, 0)  # Green for recognized persons

                # Check similarity score (lower is better)
                if results[0]['distance'][0] > 0.4:  # Adjust threshold as needed
                    match_name = "Unknown"
                    match_color = (0, 0, 255)  # Keep red for uncertain matches
                else:
                    print(f"Recognized: {match_name}")  # ✅ Print only name

            # Draw bounding box and name label
            cv2.rectangle(frame, (x, y), (x + w, y + h), match_color, 3)
            cv2.putText(frame, match_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, match_color, 2)

        # Encode the frame to JPEG format for streaming
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def cleanup():
    print("Releasing camera...")
    cap.release()

atexit.register(cleanup)

if __name__ == "__main__":
    app.run(debug=True)
