import cv2
import mediapipe as mp
import numpy as np
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import math
# Distress detection using MediaPipe Pose estimation
@dataclass
class DistressAlert:
    """Data class for distress information"""
    track_id: int
    distress_type: str  # 'waving', 'struggling', 'static', 'none'
    confidence: float
    last_frame: int
    thumbnail: Optional[np.ndarray] = None
    location: Optional[Tuple[int, int, int, int]] = None  # x1, y1, x2, y2

class DistressDetector:
    """
    Detects distress signals using MediaPipe Pose estimation.
    
    Patterns detected:
    - Waving: Repeated overhead arm motion (wrist above shoulder repeatedly)
    - Struggling: Erratic, non-directional body movement
    - Static/Stranded: Minimal movement across frames
    """
    
    def __init__(self, 
                 history_frames=240,  # 8 seconds at 30fps
                 waving_threshold=3,
                 struggling_threshold=0.15,
                 static_threshold=0.02):
        """
        Initialize distress detector.
        
        Args:
            history_frames: Number of frames to analyze for patterns
            waving_threshold: Minimum wave cycles to detect waving
            struggling_threshold: Movement variance threshold for struggling
            static_threshold: Maximum movement to be considered static
        """
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.history_frames = history_frames
        self.waving_threshold = waving_threshold
        self.struggling_threshold = struggling_threshold
        self.static_threshold = static_threshold
        
        # Track pose history for each person
        self.pose_history = defaultdict(lambda: deque(maxlen=history_frames))
        self.distress_alerts = {}
        
    def analyze_person(self, person_crop: np.ndarray, track_id: int, 
                      frame_number: int, box: Tuple[int, int, int, int]) -> Optional[DistressAlert]:
        """
        Analyze a single person for distress signals.
        
        Args:
            person_crop: Cropped image of the person
            track_id: Unique identifier for the person
            frame_number: Current frame number
            box: Bounding box (x1, y1, x2, y2)
            
        Returns:
            DistressAlert if distress detected, None otherwise
        """
        if person_crop.size == 0:
            return None
            
        # Convert to RGB for MediaPipe
        rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        
        # Run pose estimation
        results = self.pose.process(rgb_crop)
        
        if not results.pose_landmarks:
            return None
            
        # Extract key landmarks
        landmarks = results.pose_landmarks.landmark
        keypoints = self._extract_keypoints(landmarks)
        
        # Store in history
        self.pose_history[track_id].append({
            'frame': frame_number,
            'keypoints': keypoints,
            'box': box
        })
        
        # Need sufficient history to detect patterns
        if len(self.pose_history[track_id]) < 30:  # At least 1 second
            return None
            
        # Analyze for distress patterns
        distress_type, confidence = self._analyze_movement_pattern(track_id)
        
        if distress_type != 'none':
            # Create thumbnail
            thumbnail = cv2.resize(person_crop, (100, 150))
            
            alert = DistressAlert(
                track_id=track_id,
                distress_type=distress_type,
                confidence=confidence,
                last_frame=frame_number,
                thumbnail=thumbnail,
                location=box
            )
            
            self.distress_alerts[track_id] = alert
            return alert
            
        return None
    
    def _extract_keypoints(self, landmarks) -> Dict[str, Tuple[float, float]]:
        """Extract relevant keypoints from MediaPipe landmarks."""
        keypoint_indices = {
            'nose': 0,
            'left_shoulder': 11,
            'right_shoulder': 12,
            'left_elbow': 13,
            'right_elbow': 14,
            'left_wrist': 15,
            'right_wrist': 16,
            'left_hip': 23,
            'right_hip': 24,
        }
        
        keypoints = {}
        for name, idx in keypoint_indices.items():
            lm = landmarks[idx]
            keypoints[name] = (lm.x, lm.y, lm.visibility)
            
        return keypoints
    
    def _analyze_movement_pattern(self, track_id: int) -> Tuple[str, float]:
        """
        Analyze movement pattern from pose history.
        
        Returns:
            Tuple of (distress_type, confidence)
        """
        history = list(self.pose_history[track_id])
        
        # Check for waving (priority: most urgent)
        waving_score = self._detect_waving(history)
        if waving_score > 0.6:
            return 'waving', waving_score
            
        # Check for struggling
        struggling_score = self._detect_struggling(history)
        if struggling_score > 0.7:
            return 'struggling', struggling_score
            
        # Check for static/stranded
        static_score = self._detect_static(history)
        if static_score > 0.8:
            return 'static', static_score
            
        return 'none', 0.0
    
    def _detect_waving(self, history: List[Dict]) -> float:
        """
        Detect waving pattern: repeated overhead arm motion.
        Wrist moves above shoulder repeatedly.
        """
        if len(history) < 60:  # Need at least 2 seconds
            return 0.0
            
        # Track wrist positions relative to shoulders
        left_arm_peaks = 0
        right_arm_peaks = 0
        
        left_wrist_trajectory = []
        right_wrist_trajectory = []
        
        for entry in history:
            kp = entry['keypoints']
            
            # Calculate if wrist is above shoulder
            left_shoulder_y = kp.get('left_shoulder', (0, 0, 0))[1]
            right_shoulder_y = kp.get('right_shoulder', (0, 0, 0))[1]
            left_wrist_y = kp.get('left_wrist', (0, 0, 0))[1]
            right_wrist_y = kp.get('right_wrist', (0, 0, 0))[1]
            
            left_wrist_trajectory.append(left_wrist_y - left_shoulder_y)
            right_wrist_trajectory.append(right_wrist_y - right_shoulder_y)
        
        # Count peaks (wrist above shoulder)
        left_arm_peaks = self._count_wave_cycles(left_wrist_trajectory)
        right_arm_peaks = self._count_wave_cycles(right_wrist_trajectory)
        
        max_peaks = max(left_arm_peaks, right_arm_peaks)
        
        if max_peaks >= self.waving_threshold:
            return min(1.0, max_peaks / (self.waving_threshold * 2))
            
        return 0.0
    
    def _count_wave_cycles(self, trajectory: List[float]) -> int:
        """Count number of wave cycles in trajectory."""
        if len(trajectory) < 10:
            return 0
            
        # Find peaks (wrist above shoulder, negative values)
        peaks = 0
        in_peak = False
        
        for i, val in enumerate(trajectory):
            if val < -0.1:  # Wrist significantly above shoulder
                if not in_peak:
                    peaks += 1
                    in_peak = True
            elif val > 0.05:  # Wrist below shoulder
                in_peak = False
                
        return peaks
    
    def _detect_struggling(self, history: List[Dict]) -> float:
        """
        Detect struggling: erratic, non-directional body movement.
        High variance in movement with no clear pattern.
        """
        if len(history) < 30:
            return 0.0
            
        # Calculate movement vectors for key body parts
        movements = {
            'shoulders': [],
            'wrists': [],
            'hips': []
        }
        
        for i in range(1, len(history)):
            prev_kp = history[i-1]['keypoints']
            curr_kp = history[i]['keypoints']
            
            # Shoulder movement
            ls_prev = prev_kp.get('left_shoulder', (0, 0, 0))
            ls_curr = curr_kp.get('left_shoulder', (0, 0, 0))
            shoulder_move = math.sqrt((ls_curr[0] - ls_prev[0])**2 + 
                                     (ls_curr[1] - ls_prev[1])**2)
            movements['shoulders'].append(shoulder_move)
            
            # Wrist movement (both wrists)
            lw_prev = prev_kp.get('left_wrist', (0, 0, 0))
            lw_curr = curr_kp.get('left_wrist', (0, 0, 0))
            rw_prev = prev_kp.get('right_wrist', (0, 0, 0))
            rw_curr = curr_kp.get('right_wrist', (0, 0, 0))
            
            wrist_move = (math.sqrt((lw_curr[0] - lw_prev[0])**2 + 
                                   (lw_curr[1] - lw_prev[1])**2) +
                         math.sqrt((rw_curr[0] - rw_prev[0])**2 + 
                                   (rw_curr[1] - rw_prev[1])**2)) / 2
            movements['wrists'].append(wrist_move)
        
        # Calculate variance in movements
        avg_variance = np.mean([
            np.var(movements['shoulders']),
            np.var(movements['wrists'])
        ])
        
        # High variance with high average movement = struggling
        avg_movement = np.mean([
            np.mean(movements['shoulders']),
            np.mean(movements['wrists'])
        ])
        
        if avg_movement > 0.05 and avg_variance > self.struggling_threshold:
            return min(1.0, avg_variance / (self.struggling_threshold * 2))
            
        return 0.0
    
    def _detect_static(self, history: List[Dict]) -> float:
        """
        Detect static/stranded: minimal movement across frames.
        """
        if len(history) < 90:  # Need at least 3 seconds
            return 0.0
            
        # Calculate total movement across all keypoints
        total_movement = 0
        comparison_count = 0
        
        for i in range(1, len(history)):
            prev_kp = history[i-1]['keypoints']
            curr_kp = history[i]['keypoints']
            
            for key in prev_kp.keys():
                if key in curr_kp:
                    prev = prev_kp[key]
                    curr = curr_kp[key]
                    
                    # Only compare if both have good visibility
                    if prev[2] > 0.5 and curr[2] > 0.5:
                        movement = math.sqrt((curr[0] - prev[0])**2 + 
                                           (curr[1] - prev[1])**2)
                        total_movement += movement
                        comparison_count += 1
        
        if comparison_count == 0:
            return 0.0
            
        avg_movement = total_movement / comparison_count
        
        # Very low movement = static
        if avg_movement < self.static_threshold:
            # Higher confidence the longer they've been static
            duration_factor = min(1.0, len(history) / 180)  # 6 seconds = max
            return 0.8 + (0.2 * duration_factor)
            
        return 0.0
    
    def get_all_alerts(self) -> List[DistressAlert]:
        """Get all current distress alerts."""
        return list(self.distress_alerts.values())
    
    def clear_old_alerts(self, current_frame: int, timeout_frames: int = 150):
        """Clear alerts that haven't been updated recently."""
        to_remove = []
        for track_id, alert in self.distress_alerts.items():
            if current_frame - alert.last_frame > timeout_frames:
                to_remove.append(track_id)
                
        for track_id in to_remove:
            del self.distress_alerts[track_id]
            if track_id in self.pose_history:
                del self.pose_history[track_id]
    
    def cleanup(self):
        """Release resources."""
        self.pose.close()
