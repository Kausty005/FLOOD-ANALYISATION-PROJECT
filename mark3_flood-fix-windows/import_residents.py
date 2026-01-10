import json
import os
import sys
from app import app
from database import add_resident, db
from face_rec import generate_embedding
import shutil
import os

def import_residents(data_dir="extracted_faces"):
    """
    Reads metadata.json from data_dir and imports residents into the database.
    """
    metadata_path = os.path.join(data_dir, "metadata.json")
    
    if not os.path.exists(metadata_path):
        print(f"Error: Metadata file '{metadata_path}' not found.")
        return

    print(f"Reading metadata from: {metadata_path}")
    
    with open(metadata_path, "r") as f:
        metadata_list = json.load(f)
        
    print(f"Found {len(metadata_list)} entries. Starting import...")
    
    imported_count = 0
    skipped_count = 0
    
    # We need app context to interact with the database
    with app.app_context():
        # Ensure tables exist
        db.create_all()
        
        for entry in metadata_list:
            image_filename = entry.get("image_id")
            if not image_filename:
                print("Skipping entry: Missing image_id")
                skipped_count += 1
                continue
                
            image_path = os.path.join(data_dir, image_filename)
            
            # Check if file exists
            if not os.path.exists(image_path):
                print(f"Skipping entry: Image file not found '{image_path}'")
                skipped_count += 1
                continue
                
            # Generate Embedding
            # We need to generate it again because we didn't save it in metadata.json
            # (saving embeddings in JSON is possible but can be large, and we might want to regenerate with current model settings)
            print(f"Processing {entry['name']} ({image_filename})...")
            embedding = generate_embedding(image_path)
            
            if not embedding:
                print(f"Skipping entry: Could not generate embedding for '{image_path}'")
                skipped_count += 1
                continue
                
            # Add to Database
            # We use the absolute path for the photo so the app can find it
            # Or we could copy it to the uploads folder. 
            # For now, let's use the absolute path of where it currently is.
            abs_image_path = os.path.abspath(image_path)

            # convert to relative path and save image to uploads
            # save image to uploads folder
            relative_image_path = os.path.join(app.config["UPLOAD_FOLDER"], image_filename)
            shutil.copy(image_path, relative_image_path)
            
            try:
                add_resident(
                    name=entry.get("name", "Unknown"),
                    age=entry.get("age", 30),
                    address=entry.get("address", "Unknown"),
                    medical_conditions=entry.get("medical_conditions", "None"),
                    photo_path=relative_image_path,
                    embedding=embedding
                )
                imported_count += 1
                print(f"✅ Imported: {entry['name']} ({relative_image_path})")
            except Exception as e:
                print(f"❌ Error adding resident {entry['name']}: {e}")
                skipped_count += 1

    print("-" * 30)
    print(f"Import finished.")
    print(f"Successfully imported: {imported_count}")
    print(f"Skipped: {skipped_count}")

if __name__ == "__main__":
    data_directory = "extracted_faces"
    if len(sys.argv) > 1:
        data_directory = sys.argv[1]
        
    import_residents(data_directory)
