# FloodGuard AI - People Tracking & Demographics Analysis System

FloodGuard AI is a comprehensive computer vision system designed for real-time people tracking, demographics estimation, and distress detection in flood scenarios. It leverages YOLOv12 for robust object tracking and Caffe-based deep learning models for age and gender classification.

## Key Features

*   **Real-Time Tracking**: Utilizes YOLOv12 with BotSort for high-accuracy tracking of individuals in complex environments.
*   **Demographics Analysis**: Estimates age group and gender for each tracked individual using specialized deep learning models.
*   **Distress Detection**: Automatically identifies potential distress signals (e.g., waving, struggling) to prioritize rescue efforts.
*   **Resident Identification**: Matches detected faces against a registered database of residents to provide identity and medical information.
*   **Bulk Data Ingestion**: Tools to extract faces from video footage and batch-import them into the resident database.
*   **Web Dashboard**: A responsive, modern interface for monitoring live feeds, managing residents, and viewing analytics.

## System Architecture

The following diagram illustrates the high-level data flow and user interaction within the system.

```mermaid
graph TD
    User[User / Operator] -->|Access| WebUI[Web Dashboard]
    WebUI -->|Upload Video| Server[Flask Server]
    WebUI -->|View Live Feed| Server
    
    subgraph "Core Processing Engine"
        Server -->|Frame| YOLO[YOLOv12 Tracker]
        YOLO -->|BBox & ID| Logic[Analysis Logic]
        Logic -->|Crop| FaceDet[Face Detection]
        FaceDet -->|Face ROI| Demo[Age/Gender Model]
        FaceDet -->|Face ROI| Recog[Face Recognition]
        Logic -->|Motion Analysis| Distress[Distress Detector]
    end
    
    subgraph "Data Storage"
        Recog <-->|Match| DB[(SQLite Database)]
        Logic -->|Log| CSV[Data Logs]
    end
    
    Logic -->|Annotated Frame| WebUI
```

## Prerequisites

*   **Python**: Version 3.12 or higher.
*   **Package Manager**: `uv` is recommended for dependency management.

### Required Models

Ensure the following model files are present in the `models/` directory:

*   `yolo12s.pt`
*   `age_net_deploy.prototxt`
*   `age_net.caffemodel`
*   `gender_net_deploy.prototxt`
*   `gender_net.caffemodel`

## Installation

1.  **Clone the Repository**
    Navigate to the project directory.

2.  **Install Dependencies**
    First, install `uv`:
    ```bash
    pip install uv
    ```
    Then, sync the project dependencies:
    ```bash
    uv sync
    ```

## Usage

### Starting the Application

Run the main application script:

```bash
uv run app.py
```

Access the web interface at `http://localhost:5000`.

### Dashboard Operations

1.  **Live Monitoring**: Toggle the webcam feed to view real-time tracking and analysis.
2.  **Video Processing**: Upload pre-recorded flood footage to generate a comprehensive demographics report.
3.  **Resident Management**: Navigate to the "Residents" page to manually add or remove individuals from the database.

## Bulk Data Ingestion

For scenarios where you have video footage of residents (e.g., from prior surveys) and wish to populate the database efficiently, use the provided utility scripts.

### Step 1: Extract Faces from Video

The `extract_faces.py` script processes a video file, detects faces, ensures uniqueness using DeepFace, and saves them with estimated metadata.

```bash
python extract_faces.py <path_to_video_file> 
```

*   **Input**: Path to the source video file.
*   **Output**: Directory containing cropped face images and a `metadata.json` file (default: `extracted_faces`).

### Step 2: Import to Database

The `import_residents.py` script reads the generated metadata and images, generates embeddings, and populates the SQLite database.

```bash
python import_residents.py
```

*   **Input**: Directory containing the output from Step 1 (default: `extracted_faces`).
*   **Action**: Adds valid entries to the database and copies images to the `uploads/` folder.

## Project Structure

*   `app.py`: Main entry point and Flask application logic.
*   `distress_detector.py`: Logic for analyzing movement patterns to detect distress.
*   `extract_faces.py`: Utility for bulk face extraction from video.
*   `import_residents.py`: Utility for batch importing residents.
*   `models/`: Directory for deep learning model weights and configurations.
*   `static/`: CSS, JavaScript, and processed video artifacts.
*   `templates/`: HTML templates for the web interface.
*   `uploads/`: Storage for uploaded videos and resident photos.
