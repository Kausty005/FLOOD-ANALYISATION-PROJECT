from deepface import DeepFace
import cv2
import numpy as np
import os
from database import get_all_residents

# Ensure models are downloaded or handle first run gracefully
# DeepFace will download models automatically to ~/.deepface/weights/

def generate_embedding(image_path):
    """
    Generate a face embedding for a given image path.
    Returns the embedding as a list of floats.
    """
    try:
        # Use VGG-Face for good balance of speed and accuracy
        embedding_objs = DeepFace.represent(
            img_path=image_path,
            model_name="VGG-Face",
            enforce_detection=True
        )
        # Return the embedding of the first face found
        if embedding_objs:
            return embedding_objs[0]["embedding"]
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None

def recognize_face(face_img_bgr, threshold=0.4):
    """
    Compare a face image (numpy array BGR) against stored resident embeddings.
    Returns the matched resident dict or None.
    """
    try:
        # DeepFace expects RGB or BGR (it handles it, but let's be consistent)
        # DeepFace.represent accepts numpy array
        
        # Generate embedding for the input face
        # enforce_detection=False because we already detected the face with YOLO/Haar
        target_embedding_objs = DeepFace.represent(
            img_path=face_img_bgr,
            model_name="VGG-Face",
            enforce_detection=False
        )
        
        if not target_embedding_objs:
            return None
            
        target_embedding = target_embedding_objs[0]["embedding"]
        
        residents = get_all_residents()
        best_match = None
        min_distance = float("inf")
        
        for resident in residents:
            if not resident.embedding:
                continue
                
            # Calculate Cosine Distance
            # Cosine Distance = 1 - Cosine Similarity
            # DeepFace uses this metric often. 
            # Scipy's cosine is 1 - (u.v / |u||v|)
            
            source_embedding = resident.embedding # Already a list via model property
            
            # Manual Cosine Distance Calculation
            a = np.array(target_embedding)
            b = np.array(source_embedding)
            dot_product = np.dot(a, b)
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            
            cosine_similarity = dot_product / (norm_a * norm_b)
            distance = 1 - cosine_similarity
            
            # print(f"DEBUG: Distance to {resident.name}: {distance}")
            
            if distance < threshold and distance < min_distance:
                min_distance = distance
                best_match = resident
                
        if best_match:
            print(f"DEBUG: Match found! {best_match.name} (Dist: {min_distance})")
        return best_match

    except Exception as e:
        print(f"Error recognizing face: {e}")
        return None
