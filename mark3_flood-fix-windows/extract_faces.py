import cv2
import os
import sys
import time
import json
import random
import numpy as np
from deepface import DeepFace

# Model Paths (Same as app.py)
AGE_PROTO = "models/age_net_deploy.prototxt"
AGE_MODEL = "models/age_net.caffemodel"
GENDER_PROTO = "models/gender_net_deploy.prototxt"
GENDER_MODEL = "models/gender_net.caffemodel"

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
AGE_GROUPS = ["(0-2)", "(4-6)", "(8-12)", "(15-20)", "(25-32)", "(38-43)", "(48-53)", "(60-100)"]
GENDER_LIST = ["Male", "Female"]

FIRST_NAMES = [
    # Boys
    "Aarav", "Vihaan", "Arjun", "Reyansh", "Rohan",
    "Krishna", "Ishaan", "Aditya", "Kunal", "Siddharth",
    "Yash", "Vivaan", "Atharva", "Dev", "Lakshya",
    
    # Girls
    "Diya", "Saanvi", "Ananya", "Aadhya", "Pari",
    "Kiara", "Myra", "Ira", "Avni", "Riya",
    "Nisha", "Pooja", "Meera", "Anvi", "Tanvi"
]
LAST_NAMES = [
    "Patel", "Sharma", "Singh", "Kumar",
    "Gupta", "Verma", "Shah", "Mehta",
    "Joshi", "Iyer", "Chatterjee",
    "Banerjee", "Mukherjee", "Ghosh",
    "Desai", "Kulkarni", "Bhosale",
    "Rao", "Shetty", "Malhotra"
]

def generate_random_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"

def estimate_demographics(face_img, age_net, gender_net):
    try:
        blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
        
        # Gender
        gender_net.setInput(blob)
        gender_preds = gender_net.forward()[0]
        gender = GENDER_LIST[gender_preds.argmax()]
        
        # Age
        age_net.setInput(blob)
        age_preds = age_net.forward()[0]
        age_range = AGE_GROUPS[age_preds.argmax()]
        
        # Convert range to a single approximate number for the DB
        # e.g., "(25-32)" -> 28
        parts = age_range.strip("()").split("-")
        approx_age = int((int(parts[0]) + int(parts[1])) / 2)
        
        return approx_age, gender
    except Exception as e:
        print(f"Demographics error: {e}")
        return 30, "Male" # Default fallback

def get_embedding_and_verify(face_img):
    """
    Generates embedding using DeepFace. 
    If enforce_detection=True passes, it means it's a valid face.
    Returns embedding if valid, None otherwise.
    """
    try:
        # Use VGG-Face for consistency with app.py
        # enforce_detection=True ensures it's a face
        # We pass the crop directly. DeepFace will try to detect a face IN the crop.
        # Since we added margin, it should work.
        embedding_objs = DeepFace.represent(
            img_path=face_img,
            model_name="VGG-Face",
            enforce_detection=True,
            detector_backend="opencv" # Fast detector for verification
        )
        if embedding_objs:
            return embedding_objs[0]["embedding"]
    except ValueError:
        # Face could not be detected
        return None
    except Exception as e:
        print(f"DeepFace error: {e}")
        return None
    return None

def is_duplicate(new_embedding, saved_embeddings, threshold=0.3):
    """
    Checks if the new embedding is similar to any saved embedding.
    Threshold 0.3 is stricter than 0.4 to ensure we don't merge different people,
    but we want to merge same person (duplicates).
    """
    if not saved_embeddings:
        return False
        
    a = np.array(new_embedding)
    
    for saved in saved_embeddings:
        b = np.array(saved)
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        cosine_similarity = dot_product / (norm_a * norm_b)
        distance = 1 - cosine_similarity
        
        if distance < threshold:
            return True # It is a duplicate
            
    return False

def extract_faces(video_path, output_dir="extracted_faces"):
    """
    Extracts faces from a video file, verifies with DeepFace, removes duplicates,
    estimates demographics, and saves to output directory with metadata.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Load Models
    print("Loading models...")
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)
        gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Ensure you are running this from the project root where 'models/' directory exists.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{video_path}'.")
        return

    frame_count = 0
    face_count = 0
    saved_count = 0
    metadata_list = []
    saved_embeddings = []
    
    print(f"Processing video: {video_path}")
    print(f"Saving faces to: {output_dir}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        
        # Skip frames to avoid too many duplicates (process every 10th frame)
        if frame_count % 10 != 0:
            continue
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        for (x, y, w, h) in faces:
            face_count += 1
            
            # Add margin
            margin = 20
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(frame.shape[1], x + w + margin)
            y2 = min(frame.shape[0], y + h + margin)
            
            face_crop = frame[y1:y2, x1:x2]
            
            if face_crop.size == 0:
                continue

            # 1. Verify with DeepFace and Get Embedding
            embedding = get_embedding_and_verify(face_crop)
            
            if embedding is None:
                # Not a valid face according to DeepFace
                continue
                
            # 2. Check for Duplicates
            if is_duplicate(embedding, saved_embeddings):
                continue

            # If unique and valid:
            saved_embeddings.append(embedding)
            saved_count += 1

            # Estimate Demographics
            age, gender = estimate_demographics(face_crop, age_net, gender_net)
            name = generate_random_name()
            
            # Save Image
            image_filename = f"face_{saved_count}.jpg"
            image_path = os.path.join(output_dir, image_filename)
            cv2.imwrite(image_path, face_crop)
            
            # Add to metadata
            metadata = {
                "image_id": image_filename,
                "age": age,
                "gender": gender,
                "name": name,
                "address": "Unknown", # Placeholder
                "medical_conditions": "None" # Placeholder
            }
            metadata_list.append(metadata)

        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames. Found {face_count} candidates. Saved {saved_count} unique faces...")

    cap.release()
    
    # Save Metadata JSON
    json_path = os.path.join(output_dir, "metadata.json")
    with open(json_path, "w") as f:
        json.dump(metadata_list, f, indent=4)
        
    print(f"Done! Processed {frame_count} frames.")
    print(f"Total candidates: {face_count}")
    print(f"Total unique faces saved: {saved_count}")
    print(f"Metadata saved to: {json_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_faces.py <video_path> [output_dir]")
    else:
        video = sys.argv[1]
        out = sys.argv[2] if len(sys.argv) > 2 else "extracted_faces"
        extract_faces(video, out)
