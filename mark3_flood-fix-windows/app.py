from flask import Flask, Response, redirect, render_template, request, url_for, send_from_directory, jsonify
import os
import time
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from database import db, add_resident, get_all_residents, delete_resident
from face_rec import generate_embedding, recognize_face
from distress_detector import DistressDetector, DistressAlert
import base64
import json

# =========================================================================
# 1. CONFIGURATION AND CONSTANTS
# =========================================================================

print("🚀 Starting YOLOv12 People Tracking Setup...")

# File and Model Paths
MODEL_NAME = "yolo12s.pt"
TRACKER_TYPE = "botsort.yaml"
AGE_PROTO = "models/age_net_deploy.prototxt"
AGE_MODEL = "models/age_net.caffemodel"
GENDER_PROTO = "models/gender_net_deploy.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"

# Constants for Demographics Estimation
AGE_GROUPS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)",
]
GENDER_LIST = ["Male", "Female"]
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# Configuration for challenging conditions
MIN_FACE_SIZE = 40
FACE_SCALE_FACTOR = 1.05
FACE_MIN_NEIGHBORS = 6
DETECTION_SAMPLES = 3

# Global Model Variables
face_cascade = None
age_net = None
gender_net = None
yolo_model = None
distress_detector = None

# =========================================================================
# 2. FLASK SETUP
# =========================================================================

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["STATIC_FOLDER"] = STATIC_FOLDER
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///residents.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)
with app.app_context():
    db.create_all()

# Global variables
global_demographics_data = []
global_distress_alerts = []

# =========================================================================
# 3. HELPER FUNCTIONS
# =========================================================================

def estimate_demographics_multi_sample(face_img, samples=3):
    """Run detection multiple times and take majority vote for accuracy"""
    try:
        face_img = cv2.resize(face_img, (227, 227))
        lab = cv2.cvtColor(face_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

        gender_votes = []
        age_votes = []

        for _ in range(samples):
            blob = cv2.dnn.blobFromImage(
                enhanced, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False
            )

            gender_net.setInput(blob)
            gender_preds = gender_net.forward()[0]
            gender_conf = max(gender_preds)

            if gender_conf > 0.6:
                gender_votes.append(GENDER_LIST[gender_preds.argmax()])

            age_net.setInput(blob)
            age_preds = age_net.forward()[0]
            age_conf = max(age_preds)

            if age_conf > 0.5:
                age_range = AGE_GROUPS[age_preds.argmax()]
                age_num = int(age_range.strip("()").split("-")[0])
                if age_num < 15:
                    age_votes.append("Child")
                elif age_num >= 60:
                    age_votes.append("Elderly")
                else:
                    age_votes.append("Adult")

        if len(gender_votes) >= 2:
            gender = max(set(gender_votes), key=gender_votes.count)
        else:
            gender = "N/A"

        if len(age_votes) >= 2:
            age_category = max(set(age_votes), key=age_votes.count)
        else:
            age_category = "N/A"

        return age_category, gender
    except Exception as e:
        print(f"Demographics estimation failed: {e}")
        return "N/A", "N/A"

# =========================================================================
# 4. CORE PROCESSING FUNCTION WITH DISTRESS DETECTION
# =========================================================================

def process_video_stream(input_source, log_file_name="demographics_tracking_log.csv", is_webcam=False):
    """Generator function to yield processed video frames for Flask streaming."""
    global global_demographics_data, global_distress_alerts
    
    if not is_webcam:
        global_demographics_data = []
        global_distress_alerts = []

    tracked_ids = {}
    detection_attempts = {}

    cap = cv2.VideoCapture(input_source)
    if not cap.isOpened():
        print(f"❌ ERROR: Could not open video source: {input_source}")
        return

    frame_id = 0
    start_time = time.time()

    # Video Writer for flood video output
    out = None
    output_path = None
    if not is_webcam:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 30.0
        output_path = os.path.join(STATIC_FOLDER, "processed_flood_video.mp4")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps_out, (frame_width, frame_height))
        print(f"💾 Saving processed flood video to {output_path}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1

        # YOLO Tracking
        results = yolo_model.track(
            frame, persist=True, classes=[0], tracker=TRACKER_TYPE,
            verbose=False, conf=0.3, iou=0.4, max_det=50,
        )

        annotated_frame = frame.copy()
        current_distress_count = 0
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box
                x1 = np.clip(x1, 0, frame.shape[1])
                x2 = np.clip(x2, 0, frame.shape[1])
                y1 = np.clip(y1, 0, frame.shape[0])
                y2 = np.clip(y2, 0, frame.shape[0])

                if x2 <= x1 or y2 <= y1:
                    continue

                person_crop = frame[y1:y2, x1:x2]
                if person_crop.size == 0:
                    continue

                if track_id not in detection_attempts:
                    detection_attempts[track_id] = 0

                age_category, gender = "N/A", "N/A"
                identity_name = "Unknown"
                identity_info = None
                face_crop = None
                distress_alert = None

                # === DISTRESS DETECTION ===
                distress_result = distress_detector.analyze_person(
                    person_crop, track_id, frame_id, (x1, y1, x2, y2)
                )
                
                if distress_result:
                    distress_alert = distress_result
                    current_distress_count += 1

                # === DEMOGRAPHICS AND FACE RECOGNITION ===
                current_gender = tracked_ids.get(track_id, {}).get("gender", "N/A")
                if current_gender == "N/A" and detection_attempts[track_id] < 10:
                    try:
                        h, w = person_crop.shape[:2]
                        upper_crop = person_crop[0:int(h * 0.6), :]

                        if upper_crop.size > 0:
                            enhanced = cv2.convertScaleAbs(upper_crop, alpha=1.3, beta=20)
                            gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
                            faces = face_cascade.detectMultiScale(
                                gray, scaleFactor=FACE_SCALE_FACTOR,
                                minNeighbors=FACE_MIN_NEIGHBORS,
                                minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE),
                                flags=cv2.CASCADE_SCALE_IMAGE,
                            )

                            if len(faces) > 0:
                                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])

                                if fy < h * 0.4:
                                    face_crop_img = upper_crop[fy:fy + fh, fx:fx + fw]

                                    if face_crop_img.size > 0 and fw >= MIN_FACE_SIZE and fh >= MIN_FACE_SIZE:
                                        age_category, gender = estimate_demographics_multi_sample(
                                            face_crop_img, DETECTION_SAMPLES
                                        )

                                        if fw >= 50 and fh >= 50:
                                            matched_resident = recognize_face(face_crop_img)
                                            if matched_resident:
                                                identity_name = matched_resident.name
                                                identity_info = {
                                                    "name": matched_resident.name,
                                                    "age": matched_resident.age,
                                                    "address": matched_resident.address,
                                                    "medical_conditions": matched_resident.medical_conditions,
                                                    "photo_path": matched_resident.photo_path
                                                }
                                                _, buffer = cv2.imencode('.jpg', face_crop_img)
                                                face_crop = base64.b64encode(buffer).decode('utf-8')

                                        if gender != "N/A":
                                            cv2.rectangle(
                                                annotated_frame,
                                                (x1 + fx, y1 + fy),
                                                (x1 + fx + fw, y1 + fy + fh),
                                                (0, 255, 255), 2,
                                            )

                            detection_attempts[track_id] += 1
                    except Exception as e:
                        print(f"Face detection error: {e}")
                        detection_attempts[track_id] += 1

                # Store/Update in dictionary
                if track_id not in tracked_ids:
                    tracked_ids[track_id] = {
                        "age_category": age_category,
                        "gender": gender,
                        "identity_name": identity_name,
                        "identity_info": identity_info,
                        "face_crop": face_crop,
                        "distress": distress_alert
                    }
                else:
                    current_data = tracked_ids[track_id]
                    should_update = False
                    
                    if gender != "N/A" and current_data["gender"] == "N/A":
                        should_update = True
                        
                    if identity_name != "Unknown" and current_data["identity_name"] == "Unknown":
                        should_update = True
                        
                    if distress_alert:
                        should_update = True
                        
                    if should_update:
                        tracked_ids[track_id] = {
                            "age_category": age_category if age_category != "N/A" else current_data["age_category"],
                            "gender": gender if gender != "N/A" else current_data["gender"],
                            "identity_name": identity_name if identity_name != "Unknown" else current_data["identity_name"],
                            "identity_info": identity_info if identity_name != "Unknown" else current_data["identity_info"],
                            "face_crop": face_crop if face_crop else current_data.get("face_crop"),
                            "distress": distress_alert if distress_alert else current_data.get("distress")
                        }

                # Display label and box
                stored = tracked_ids[track_id]
                label = f"ID:{track_id} | {stored['gender']} | {stored['age_category']}"
                if stored.get('identity_name') and stored['identity_name'] != "Unknown":
                    label += f" | {stored['identity_name']}"
                
                # Add distress indicator
                if stored.get('distress'):
                    label += f" | ⚠️ {stored['distress'].distress_type.upper()}"
                
                # Box color based on status
                box_color = (0, 255, 0)  # Green - normal
                if stored.get('distress'):
                    # Red for distress
                    if stored['distress'].distress_type == 'waving':
                        box_color = (0, 0, 255)  # Bright red for waving
                    elif stored['distress'].distress_type == 'struggling':
                        box_color = (0, 100, 255)  # Orange for struggling
                    else:  # static
                        box_color = (0, 165, 255)  # Yellow for static
                elif stored.get('identity_name') and stored['identity_name'] != "Unknown":
                    box_color = (255, 0, 0)  # Blue for identified
                elif stored["gender"] == "N/A":
                    box_color = (128, 128, 128)  # Gray for undetected

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(
                    annotated_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2,
                )

        # Clear old distress alerts
        distress_detector.clear_old_alerts(frame_id)

        # Display Stats on Frame
        fps = frame_id / (time.time() - start_time)
        total_tracked = len(tracked_ids)
        detected = sum(1 for p in tracked_ids.values() if p["gender"] != "N/A")
        distress_count = len(distress_detector.get_all_alerts())

        cv2.putText(
            annotated_frame,
            f"Frame: {frame_id} | FPS: {fps:.1f} | Tracked: {total_tracked} | Detected: {detected} | DISTRESS: {distress_count}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )

        # Stream Output
        ret, buffer = cv2.imencode(".jpg", annotated_frame)
        frame_bytes = buffer.tobytes()

        if out:
            out.write(annotated_frame)

        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

    # Cleanup and populate global data
    cap.release()
    if out:
        out.release()
        
        # Populate global_demographics_data for table display
        for track_id, data in tracked_ids.items():
            global_demographics_data.append({
                "track_id": track_id,
                "identity": data["identity_name"],
                "identity_name": data["identity_name"],
                "identity_info": data["identity_info"],
                "age_category": data["age_category"],
                "gender": data["gender"],
                "face_crop": data["face_crop"],
                "distress": data.get("distress")
            })
        
        # Populate distress alerts
        global_distress_alerts = distress_detector.get_all_alerts()
        
        print(f"✅ Video processed. Total: {len(tracked_ids)}, Detected: {detected}, Distress: {len(global_distress_alerts)}")

# =========================================================================
# 5. FLASK ROUTES
# =========================================================================

@app.route("/")
def index():
    """Main page where all options are available."""
    processed_video_exists = os.path.exists(
        os.path.join(STATIC_FOLDER, "processed_flood_video.mp4")
    )

    total_tracked = len(global_demographics_data)
    demographics_detected = sum(
        1 for d in global_demographics_data if d["gender"] != "N/A"
    )
    
    # Prepare distress alerts for display
    distress_alerts_display = []
    for alert in global_distress_alerts:
        thumbnail_b64 = None
        if alert.thumbnail is not None:
            _, buffer = cv2.imencode('.jpg', alert.thumbnail)
            thumbnail_b64 = base64.b64encode(buffer).decode('utf-8')
            
        distress_alerts_display.append({
            'track_id': alert.track_id,
            'distress_type': alert.distress_type,
            'confidence': round(alert.confidence * 100, 1),
            'thumbnail': thumbnail_b64,
            'location': alert.location
        })

    return render_template(
        "index.html",
        data=global_demographics_data,
        total_tracked=total_tracked,
        demographics_detected=demographics_detected,
        processed_video_exists=processed_video_exists,
        distress_alerts=distress_alerts_display
    )

@app.route("/video_feed/<source_type>")
def video_feed(source_type):
    """Route to stream the processed video frames."""
    if source_type == "webcam":
        return Response(
            process_video_stream(0, is_webcam=True),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
    elif source_type == "flood_video":
        uploaded_file_path = os.path.join(
            app.config["UPLOAD_FOLDER"], "flood_footage.mp4"
        )
        if not os.path.exists(uploaded_file_path):
            return "Flood video file not found. Please upload it first.", 404

        return Response(
            process_video_stream(uploaded_file_path, is_webcam=False),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
    return "Invalid source type", 400

@app.route("/upload", methods=["POST"])
def upload_file():
    """Handles file upload for flood video."""
    if "file" not in request.files:
        return redirect(url_for("index"))
    file = request.files["file"]
    if file.filename == "":
        return redirect(url_for("index"))
    if file:
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], "flood_footage.mp4")
        file.save(filepath)
        print(f"📁 Video uploaded successfully to {filepath}")

        # Process the video
        for _ in process_video_stream(filepath, is_webcam=False):
            pass

        return redirect(url_for("index"))

# =========================================================================
# 6. API ENDPOINTS FOR DISTRESS AND IDENTITY
# =========================================================================

@app.route("/api/distress/analyze", methods=["POST"])
def api_analyze_distress():
    """
    API endpoint to analyze video for distress signals.
    Accepts: video file
    Returns: JSON with distress classifications
    """
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400
        
    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
        
    # Save temporarily
    temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"temp_{int(time.time())}.mp4")
    file.save(temp_path)
    
    try:
        # Process video for distress
        cap = cv2.VideoCapture(temp_path)
        distress_results = []
        frame_count = 0
        temp_detector = DistressDetector()
        
        # Run YOLO + Distress detection
        while cap.isOpened() and frame_count < 300:  # Limit to ~10 seconds
            ret, frame = cap.read()
            if not ret:
                break
                
            results = yolo_model.track(frame, persist=True, classes=[0], tracker=TRACKER_TYPE, verbose=False)
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                
                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = box
                    person_crop = frame[y1:y2, x1:x2]
                    
                    if person_crop.size > 0:
                        alert = temp_detector.analyze_person(person_crop, track_id, frame_count, tuple(box))
                        if alert:
                            distress_results.append({
                                "track_id": int(track_id),
                                "distress_type": alert.distress_type,
                                "confidence": float(alert.confidence),
                                "frame": frame_count
                            })
            
            frame_count += 1
        
        cap.release()
        temp_detector.cleanup()
        os.remove(temp_path)
        
        return jsonify({
            "success": True,
            "frames_processed": frame_count,
            "distress_detections": distress_results
        })
        
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({"error": str(e)}), 500

@app.route("/api/identity/analyze", methods=["POST"])
def api_analyze_identity():
    """
    API endpoint to analyze video for face recognition.
    Accepts: video file
    Returns: JSON with identity matches
    """
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400
        
    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
        
    temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"temp_identity_{int(time.time())}.mp4")
    file.save(temp_path)
    
    try:
        cap = cv2.VideoCapture(temp_path)
        identity_results = []
        frame_count = 0
        processed_ids = set()
        
        while cap.isOpened() and frame_count < 300:
            ret, frame = cap.read()
            if not ret:
                break
                
            results = yolo_model.track(frame, persist=True, classes=[0], tracker=TRACKER_TYPE, verbose=False)
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                
                for box, track_id in zip(boxes, track_ids):
                    if track_id in processed_ids:
                        continue
                        
                    x1, y1, x2, y2 = box
                    person_crop = frame[y1:y2, x1:x2]
                    
                    if person_crop.size > 0:
                        h, w = person_crop.shape[:2]
                        upper_crop = person_crop[0:int(h * 0.6), :]
                        
                        if upper_crop.size > 0:
                            gray = cv2.cvtColor(upper_crop, cv2.COLOR_BGR2GRAY)
                            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
                            
                            if len(faces) > 0:
                                fx, fy, fw, fh = faces[0]
                                face_crop = upper_crop[fy:fy+fh, fx:fx+fw]
                                
                                if face_crop.size > 0 and fw >= 50 and fh >= 50:
                                    matched = recognize_face(face_crop)
                                    
                                    result = {
                                        "track_id": int(track_id),
                                        "frame": frame_count,
                                        "identified": matched is not None
                                    }
                                    
                                    if matched:
                                        result["identity"] = {
                                            "name": matched.name,
                                            "age": matched.age,
                                            "address": matched.address,
                                            "medical_conditions": matched.medical_conditions
                                        }
                                    
                                    identity_results.append(result)
                                    processed_ids.add(track_id)
            
            frame_count += 1
        
        cap.release()
        os.remove(temp_path)
        
        return jsonify({
            "success": True,
            "frames_processed": frame_count,
            "identity_matches": identity_results
        })
        
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({"error": str(e)}), 500

# =========================================================================
# 7. RESIDENT MANAGEMENT ROUTES
# =========================================================================

@app.route("/residents", methods=["GET", "POST"])
def residents():
    """Manage residents database."""
    if request.method == "POST":
        name = request.form.get("name")
        age = request.form.get("age")
        address = request.form.get("address")
        medical = request.form.get("medical")
        
        if "photo" not in request.files:
            return "No photo uploaded", 400
            
        file = request.files["photo"]
        if file.filename == "":
            return "No selected file", 400
            
        if file:
            filename = f"{int(time.time())}_{file.filename}"
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            
            embedding = generate_embedding(filepath)
            
            if embedding:
                add_resident(name, age, address, medical, filepath, embedding)
                print(f"✅ Added resident: {name}")
            else:
                print("❌ Failed to generate embedding for resident")
                return "Failed to detect face in photo", 400
                
        return redirect(url_for("residents"))
        
    all_residents = get_all_residents()
    return render_template("residents.html", residents=all_residents)

@app.route("/delete_resident/<int:resident_id>")
def delete_resident_route(resident_id):
    delete_resident(resident_id)
    return redirect(url_for("residents"))

@app.route("/api/residents", methods=["GET"])
def api_list_residents():
    """API endpoint to list all residents."""
    residents = get_all_residents()
    return jsonify({
        "success": True,
        "residents": [{
            "id": r.id,
            "name": r.name,
            "age": r.age,
            "address": r.address,
            "medical_conditions": r.medical_conditions
        } for r in residents]
    })

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# =========================================================================
# 8. INITIALIZATION
# =========================================================================

if __name__ == "__main__":
    try:
        print("✅ Loading models...")
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)
        gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)
        yolo_model = YOLO(MODEL_NAME)
        distress_detector = DistressDetector()

        if face_cascade.empty() or age_net.empty() or gender_net.empty():
            raise FileNotFoundError(
                "One or more OpenCV/DNN models failed to load. Check model paths."
            )

        print("✅ All models loaded successfully!")
    except Exception as e:
        print(f"❌ FATAL ERROR during model loading: {e}")
        print("Please ensure 'models' directory exists and contains all required files.")
        exit()

    app.run(host="0.0.0.0", debug=True)
