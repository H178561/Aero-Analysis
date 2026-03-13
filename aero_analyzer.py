"""
Live Aero Analyzer - Real-time aerodynamic position analysis for cycling
Uses webcam and pose detection to analyze rider position and provide feedback
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import argparse
import sys
import tempfile
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional

try:
    import yt_dlp
except ImportError:
    yt_dlp = None


@dataclass
class AeroMetrics:
    """Stores aerodynamic metrics for a position"""
    back_angle: float  # Degrees from horizontal
    torso_angle: float  # Degrees from horizontal
    arm_angle: float  # Shoulder to hand angle
    head_position: float  # Head height relative to shoulders
    frontal_area_score: float  # 0-100, lower is better
    overall_score: float  # 0-100, higher is better
    problem_areas: List[str]


@dataclass
class BikeMetrics:
    """Stores bike fit metrics"""
    knee_angle: float  # Degrees at bottom of pedal stroke
    hip_angle: float  # Degrees (hip-shoulder-hip)
    elbow_angle: float  # Degrees
    ankle_angle: float  # Foot angle at ankle
    back_angle: float  # Torso angle from horizontal
    shoulder_to_hand_reach: float  # Normalized distance
    hip_to_hand_reach: float  # Normalized distance
    saddle_height_ratio: float  # Hip height to estimated pedal position
    stack: float  # Vertical distance from saddle to bars (normalized)
    reach: float  # Horizontal distance from saddle to bars (normalized)
    knee_over_foot: float  # Horizontal knee-over-foot tendency
    extension_ratio: float  # Overall rider extension / stretch tendency
    fit_score: float  # 0-100 higher is better
    mode: str
    position_goal: str
    fit_issues: List[str]


class AnalysisMode:
    AERO = "aero"
    BIKEFIT = "bikefit"


class PositionGoal:
    AERO = "aero"
    NEUTRAL = "neutral"
    ENDURANCE = "endurance"


class FitProfile:
    """Bike-fit targets by bike type and rider position goal."""

    @staticmethod
    def get_targets(bike_type: str, position_goal: str):
        profiles = {
            BikeType.ROAD: {
                PositionGoal.AERO: {
                    'knee_angle': (140, 148),
                    'hip_angle': (52, 68),
                    'elbow_angle': (135, 155),
                    'ankle_angle': (92, 112),
                    'back_angle': (18, 28),
                    'reach_ratio': (0.50, 0.60),
                    'stack_ratio': (0.12, 0.20),
                    'knee_over_foot': (-0.01, 0.05),
                    'extension_ratio': (0.95, 1.10)
                },
                PositionGoal.NEUTRAL: {
                    'knee_angle': (142, 150),
                    'hip_angle': (60, 78),
                    'elbow_angle': (145, 165),
                    'ankle_angle': (90, 110),
                    'back_angle': (24, 36),
                    'reach_ratio': (0.45, 0.55),
                    'stack_ratio': (0.16, 0.26),
                    'knee_over_foot': (-0.02, 0.04),
                    'extension_ratio': (0.88, 1.02)
                },
                PositionGoal.ENDURANCE: {
                    'knee_angle': (143, 151),
                    'hip_angle': (68, 88),
                    'elbow_angle': (150, 170),
                    'ankle_angle': (88, 108),
                    'back_angle': (30, 42),
                    'reach_ratio': (0.40, 0.50),
                    'stack_ratio': (0.20, 0.32),
                    'knee_over_foot': (-0.03, 0.03),
                    'extension_ratio': (0.80, 0.95)
                }
            },
            BikeType.ROAD_AERO: {
                PositionGoal.AERO: {
                    'knee_angle': (140, 148),
                    'hip_angle': (48, 64),
                    'elbow_angle': (82, 102),
                    'ankle_angle': (92, 112),
                    'back_angle': (10, 20),
                    'reach_ratio': (0.52, 0.62),
                    'stack_ratio': (0.10, 0.18),
                    'knee_over_foot': (-0.01, 0.05),
                    'extension_ratio': (1.00, 1.14)
                },
                PositionGoal.NEUTRAL: {
                    'knee_angle': (141, 149),
                    'hip_angle': (54, 70),
                    'elbow_angle': (92, 115),
                    'ankle_angle': (90, 110),
                    'back_angle': (16, 26),
                    'reach_ratio': (0.48, 0.58),
                    'stack_ratio': (0.12, 0.22),
                    'knee_over_foot': (-0.02, 0.04),
                    'extension_ratio': (0.92, 1.06)
                },
                PositionGoal.ENDURANCE: {
                    'knee_angle': (142, 150),
                    'hip_angle': (60, 76),
                    'elbow_angle': (105, 125),
                    'ankle_angle': (88, 108),
                    'back_angle': (20, 32),
                    'reach_ratio': (0.44, 0.54),
                    'stack_ratio': (0.16, 0.26),
                    'knee_over_foot': (-0.03, 0.03),
                    'extension_ratio': (0.84, 0.98)
                }
            },
            BikeType.TT_TRIATHLON: {
                PositionGoal.AERO: {
                    'knee_angle': (140, 148),
                    'hip_angle': (44, 60),
                    'elbow_angle': (82, 100),
                    'ankle_angle': (92, 112),
                    'back_angle': (5, 15),
                    'reach_ratio': (0.54, 0.64),
                    'stack_ratio': (0.08, 0.16),
                    'knee_over_foot': (0.00, 0.08),
                    'extension_ratio': (1.04, 1.18)
                },
                PositionGoal.NEUTRAL: {
                    'knee_angle': (141, 149),
                    'hip_angle': (48, 66),
                    'elbow_angle': (88, 108),
                    'ankle_angle': (90, 110),
                    'back_angle': (10, 22),
                    'reach_ratio': (0.50, 0.60),
                    'stack_ratio': (0.10, 0.18),
                    'knee_over_foot': (-0.01, 0.06),
                    'extension_ratio': (0.96, 1.10)
                },
                PositionGoal.ENDURANCE: {
                    'knee_angle': (142, 150),
                    'hip_angle': (54, 72),
                    'elbow_angle': (96, 118),
                    'ankle_angle': (88, 108),
                    'back_angle': (16, 28),
                    'reach_ratio': (0.46, 0.56),
                    'stack_ratio': (0.14, 0.24),
                    'knee_over_foot': (-0.02, 0.04),
                    'extension_ratio': (0.88, 1.02)
                }
            }
        }
        return profiles.get(bike_type, profiles[BikeType.ROAD]).get(position_goal, profiles[BikeType.ROAD][PositionGoal.NEUTRAL])


class BikeType:
    """Bike type configurations with optimal fit parameters"""
    ROAD = "road"
    ROAD_AERO = "road_aero"  # Road bike with tribars
    TT_TRIATHLON = "tt_tri"  # Time trial / Triathlon bike
    
    @staticmethod
    def get_optimal_params(bike_type: str):
        """Get optimal parameters for bike type"""
        if bike_type == BikeType.ROAD:
            return {
                'knee_angle': (140, 150),  # degrees at bottom
                'hip_angle': (60, 80),
                'elbow_angle': (140, 160),
                'back_angle': (20, 35),
                'reach_ratio': (0.45, 0.55),
                'stack_ratio': (0.15, 0.25)
            }
        elif bike_type == BikeType.ROAD_AERO:
            return {
                'knee_angle': (140, 150),
                'hip_angle': (50, 70),
                'elbow_angle': (80, 100),
                'back_angle': (10, 20),
                'reach_ratio': (0.50, 0.60),
                'stack_ratio': (0.10, 0.20)
            }
        else:  # TT_TRIATHLON
            return {
                'knee_angle': (140, 150),
                'hip_angle': (45, 65),
                'elbow_angle': (80, 100),
                'back_angle': (5, 15),
                'reach_ratio': (0.52, 0.62),
                'stack_ratio': (0.08, 0.18)
            }


def open_camera_capture(camera_index: int):
    """Open a camera capture, preferring AVFoundation on macOS."""
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(camera_index)


def list_available_cameras(max_devices: int = 10) -> List[int]:
    """Probe common camera indices and return the working ones."""
    available = []
    for index in range(max_devices):
        cap = open_camera_capture(index)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(index)
        cap.release()
    return available


def download_youtube_video(youtube_url: str) -> str:
    """Download a YouTube video to a temporary mp4 file and return its path."""
    if yt_dlp is None:
        raise RuntimeError("yt_dlp is not installed. Please run: pip install yt-dlp")

    temp_dir = tempfile.mkdtemp(prefix="aero_yt_")
    output_template = os.path.join(temp_dir, "input.%(ext)s")

    # Important: we intentionally avoid format merging here so ffmpeg is not required.
    # For analysis we only need a playable video stream.
    ydl_opts = {
        'format': 'best[ext=mp4]/bestvideo[ext=mp4]/bestvideo/best',
        'outtmpl': output_template,
        'quiet': True,
        'noprogress': True,
        'noplaylist': True
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=True)
        downloaded_path = ydl.prepare_filename(info)

    base, _ext = os.path.splitext(downloaded_path)
    final_mp4 = f"{base}.mp4"
    if os.path.exists(final_mp4):
        return final_mp4
    return downloaded_path


class PoseAnalyzer:
    """Analyzes cycling position from pose landmarks"""
    
    def __init__(self, bike_type: str = BikeType.ROAD, model_complexity: int = 0,
                 analysis_mode: str = AnalysisMode.AERO, position_goal: str = PositionGoal.NEUTRAL):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Bike type and optimal parameters
        self.bike_type = bike_type
        self.optimal_params = BikeType.get_optimal_params(bike_type)
        self.analysis_mode = analysis_mode
        self.position_goal = position_goal
        self.fit_targets = FitProfile.get_targets(bike_type, position_goal)
        
        # Reference values for optimal aero position
        self.optimal_back_angle = 10  # degrees from horizontal
        self.optimal_torso_angle = 5
        self.optimal_arm_angle = 90  # degrees at elbow

    @staticmethod
    def score_in_range(value: float, target_range: Tuple[float, float], soft_factor: float = 1.0) -> float:
        """Score 0-100 for how well a value matches a target range."""
        low, high = target_range
        if low <= value <= high:
            return 100.0
        distance = low - value if value < low else value - high
        return max(0.0, 100.0 - distance * soft_factor)

    @staticmethod
    def landmark_snapshot(landmarks):
        """Create a lightweight snapshot of landmarks for manual adjustment."""
        snapshot = []
        for lm in landmarks:
            has_visibility = False
            has_presence = False
            if hasattr(lm, 'HasField'):
                try:
                    has_visibility = bool(lm.HasField('visibility'))
                    has_presence = bool(lm.HasField('presence'))
                except Exception:
                    has_visibility = True
                    has_presence = True
            else:
                has_visibility = hasattr(lm, 'visibility')
                has_presence = hasattr(lm, 'presence')

            snapshot.append((
                float(getattr(lm, 'x', 0.0)),
                float(getattr(lm, 'y', 0.0)),
                float(getattr(lm, 'z', 0.0)),
                float(getattr(lm, 'visibility', 1.0)),
                float(getattr(lm, 'presence', 1.0)),
                has_visibility,
                has_presence
            ))
        return snapshot

    @staticmethod
    def landmarks_from_snapshot(snapshot, dx: float = 0.0, dy: float = 0.0):
        """Rebuild landmarks from snapshot and apply normalized x/y offsets."""
        rebuilt = []
        for item in snapshot:
            if len(item) >= 7:
                x, y, z, visibility, presence, has_visibility, has_presence = item[:7]
            else:
                x, y, z, visibility, presence = item
                has_visibility, has_presence = True, True

            rebuilt.append(type('obj', (object,), {
                'x': max(0.0, min(1.0, x + dx)),
                'y': max(0.0, min(1.0, y + dy)),
                'z': z,
                'visibility': visibility,
                'presence': presence,
                '_has_visibility': bool(has_visibility),
                '_has_presence': bool(has_presence),
                'HasField': lambda self, name: (name == 'visibility' and self._has_visibility) or (name == 'presence' and self._has_presence)
            })())
        return rebuilt
        
    def calculate_angle(self, p1, p2, p3):
        """Calculate angle between three points (p1-p2-p3)"""
        a = np.array([p1.x, p1.y])
        b = np.array([p2.x, p2.y])
        c = np.array([p3.x, p3.y])
        
        ba = a - b
        bc = c - b
        
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        
        return np.degrees(angle)
    
    def calculate_angle_from_horizontal(self, p1, p2):
        """Calculate angle of a line from horizontal"""
        dx = p2.x - p1.x
        dy = p2.y - p1.y
        angle = math.atan2(dy, dx)
        return abs(math.degrees(angle))
    
    def analyze_position(self, landmarks) -> Optional[AeroMetrics]:
        """Analyze pose landmarks and return aerodynamic metrics"""
        try:
            # Get key landmarks
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
            left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value]
            right_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW.value]
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
            nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
            
            # Calculate average points for left/right symmetry
            shoulder_avg = type('obj', (object,), {
                'x': (left_shoulder.x + right_shoulder.x) / 2,
                'y': (left_shoulder.y + right_shoulder.y) / 2,
                'z': (left_shoulder.z + right_shoulder.z) / 2
            })()
            
            hip_avg = type('obj', (object,), {
                'x': (left_hip.x + right_hip.x) / 2,
                'y': (left_hip.y + right_hip.y) / 2,
                'z': (left_hip.z + right_hip.z) / 2
            })()
            
            # Calculate back angle (shoulder to hip)
            back_angle = self.calculate_angle_from_horizontal(hip_avg, shoulder_avg)
            
            # Calculate torso angle (hip to shoulder to horizontal)
            torso_angle = 90 - back_angle  # Convert to degrees from horizontal
            
            # Calculate arm angles (both arms)
            left_arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_arm_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
            arm_angle = (left_arm_angle + right_arm_angle) / 2
            
            # Calculate head position (relative to shoulders)
            head_height = shoulder_avg.y - nose.y  # Negative y is up in image coords
            
            # Calculate frontal area score (simplified)
            # Based on shoulder width visibility and body height
            shoulder_width = abs(right_shoulder.x - left_shoulder.x)
            body_height = abs(hip_avg.y - shoulder_avg.y)
            frontal_area_score = (shoulder_width * 100 + body_height * 50) * 100
            
            # Identify problem areas
            problem_areas = []
            
            if back_angle > 20:
                problem_areas.append("back_too_high")
            if back_angle < 5:
                problem_areas.append("back_too_low")
            if arm_angle > 120:
                problem_areas.append("arms_too_wide")
            if head_height > 0.15:
                problem_areas.append("head_too_high")
            if shoulder_width > 0.3:
                problem_areas.append("shoulders_too_wide")
            
            # Calculate overall aero score (0-100, higher is better)
            back_angle_score = max(0, 100 - abs(back_angle - self.optimal_back_angle) * 5)
            arm_score = max(0, 100 - abs(arm_angle - self.optimal_arm_angle) * 2)
            head_score = max(0, 100 - head_height * 200) if head_height > 0 else 50
            
            overall_score = (back_angle_score * 0.4 + arm_score * 0.3 + head_score * 0.3)
            
            return AeroMetrics(
                back_angle=back_angle,
                torso_angle=torso_angle,
                arm_angle=arm_angle,
                head_position=head_height,
                frontal_area_score=frontal_area_score,
                overall_score=overall_score,
                problem_areas=problem_areas
            )
            
        except Exception as e:
            print(f"Error analyzing position: {e}")
            return None
    
    def estimate_cda(self, metrics: AeroMetrics) -> float:
        """
        Estimate relative CdA (Coefficient of Drag × Area)
        Returns relative value - use for comparison, not absolute measurements
        """
        # Base CdA for upright position (rough estimate)
        base_cda = 0.400
        
        # Adjust based on position
        # Lower back angle = lower CdA
        back_factor = 1.0 - (30 - metrics.back_angle) / 100
        
        # Better arm position = lower CdA
        arm_factor = 1.0 - (150 - metrics.arm_angle) / 300
        
        # Lower head = lower CdA
        head_factor = 1.0 + metrics.head_position * 2
        
        estimated_cda = base_cda * back_factor * arm_factor * head_factor
        
        return max(0.200, min(0.500, estimated_cda))  # Clamp to realistic range
    
    def analyze_bike_fit(self, landmarks) -> Optional[BikeMetrics]:
        """Analyze bike fit metrics from pose landmarks"""
        try:
            # Get key landmarks
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
            right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
            left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value]
            right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value]
            left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
            right_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]
            left_foot = landmarks[self.mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value]
            right_foot = landmarks[self.mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value]
            left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value]
            right_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW.value]
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
            
            # Calculate knee angle (at bottom of pedal stroke - use more extended leg)
            left_knee_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = self.calculate_angle(right_hip, right_knee, right_ankle)
            knee_angle = max(left_knee_angle, right_knee_angle)  # More extended leg
            
            # Calculate hip angle (thigh to torso)
            left_hip_angle = self.calculate_angle(left_knee, left_hip, left_shoulder)
            right_hip_angle = self.calculate_angle(right_knee, right_hip, right_shoulder)
            hip_angle = (left_hip_angle + right_hip_angle) / 2
            
            # Calculate elbow angle
            left_elbow_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_elbow_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
            elbow_angle = (left_elbow_angle + right_elbow_angle) / 2

            left_ankle_angle = self.calculate_angle(left_knee, left_ankle, left_foot)
            right_ankle_angle = self.calculate_angle(right_knee, right_ankle, right_foot)
            ankle_angle = (left_ankle_angle + right_ankle_angle) / 2
            
            # Calculate averages for symmetry
            shoulder_avg_x = (left_shoulder.x + right_shoulder.x) / 2
            shoulder_avg_y = (left_shoulder.y + right_shoulder.y) / 2
            hip_avg_x = (left_hip.x + right_hip.x) / 2
            hip_avg_y = (left_hip.y + right_hip.y) / 2
            hand_avg_x = (left_wrist.x + right_wrist.x) / 2
            hand_avg_y = (left_wrist.y + right_wrist.y) / 2
            
            # Reach measurements (normalized)
            shoulder_to_hand = math.sqrt((hand_avg_x - shoulder_avg_x)**2 + (hand_avg_y - shoulder_avg_y)**2)
            hip_to_hand = math.sqrt((hand_avg_x - hip_avg_x)**2 + (hand_avg_y - hip_avg_y)**2)
            
            # Stack and reach (relative to body)
            body_height = abs(hip_avg_y - shoulder_avg_y)
            stack = abs(hip_avg_y - hand_avg_y) / (body_height + 0.01)  # Normalized
            reach = abs(hand_avg_x - hip_avg_x) / (body_height + 0.01)  # Normalized
            back_angle = self.calculate_angle_from_horizontal(
                type('obj', (object,), {'x': hip_avg_x, 'y': hip_avg_y})(),
                type('obj', (object,), {'x': shoulder_avg_x, 'y': shoulder_avg_y})()
            )
            
            # Estimate saddle height ratio (hip to lowest foot position)
            ankle_avg_y = max(left_ankle.y, right_ankle.y)  # Lowest foot
            saddle_height_ratio = abs(hip_avg_y - ankle_avg_y) / (body_height + 0.01)
            knee_over_foot = ((left_knee.x - left_ankle.x) + (right_knee.x - right_ankle.x)) / 2
            extension_ratio = hip_to_hand / (body_height + 0.01)
            
            # Identify fit issues
            fit_issues = []
            targets = self.fit_targets
            
            if knee_angle < targets['knee_angle'][0]:
                fit_issues.append("saddle_too_high")
            elif knee_angle > targets['knee_angle'][1]:
                fit_issues.append("saddle_too_low")
            
            if hip_angle < targets['hip_angle'][0]:
                fit_issues.append("too_aggressive_position")
            elif hip_angle > targets['hip_angle'][1]:
                fit_issues.append("too_upright")
            
            if elbow_angle < targets['elbow_angle'][0]:
                fit_issues.append("arms_too_bent")
            elif elbow_angle > targets['elbow_angle'][1]:
                fit_issues.append("arms_too_straight")
            
            if reach < targets['reach_ratio'][0]:
                fit_issues.append("reach_too_short")
            elif reach > targets['reach_ratio'][1]:
                fit_issues.append("reach_too_long")
            
            if stack < targets['stack_ratio'][0]:
                fit_issues.append("bars_too_low")
            elif stack > targets['stack_ratio'][1]:
                fit_issues.append("bars_too_high")

            if ankle_angle < targets['ankle_angle'][0]:
                fit_issues.append("toes_too_dropped")
            elif ankle_angle > targets['ankle_angle'][1]:
                fit_issues.append("heels_too_dropped")

            if back_angle < targets['back_angle'][0]:
                fit_issues.append("back_too_flat_for_goal")
            elif back_angle > targets['back_angle'][1]:
                fit_issues.append("back_too_upright_for_goal")

            if knee_over_foot < targets['knee_over_foot'][0]:
                fit_issues.append("saddle_too_far_back")
            elif knee_over_foot > targets['knee_over_foot'][1]:
                fit_issues.append("saddle_too_far_forward")

            if extension_ratio < targets['extension_ratio'][0]:
                fit_issues.append("position_not_stretched_enough")
            elif extension_ratio > targets['extension_ratio'][1]:
                fit_issues.append("position_too_stretched")

            fit_score = (
                self.score_in_range(knee_angle, targets['knee_angle'], 4.0) * 0.22 +
                self.score_in_range(hip_angle, targets['hip_angle'], 3.0) * 0.18 +
                self.score_in_range(elbow_angle, targets['elbow_angle'], 2.5) * 0.10 +
                self.score_in_range(ankle_angle, targets['ankle_angle'], 2.0) * 0.08 +
                self.score_in_range(back_angle, targets['back_angle'], 3.5) * 0.12 +
                self.score_in_range(reach, targets['reach_ratio'], 250.0) * 0.10 +
                self.score_in_range(stack, targets['stack_ratio'], 250.0) * 0.08 +
                self.score_in_range(knee_over_foot, targets['knee_over_foot'], 700.0) * 0.07 +
                self.score_in_range(extension_ratio, targets['extension_ratio'], 220.0) * 0.05
            )
            
            return BikeMetrics(
                knee_angle=knee_angle,
                hip_angle=hip_angle,
                elbow_angle=elbow_angle,
                ankle_angle=ankle_angle,
                back_angle=back_angle,
                shoulder_to_hand_reach=shoulder_to_hand,
                hip_to_hand_reach=hip_to_hand,
                saddle_height_ratio=saddle_height_ratio,
                stack=stack,
                reach=reach,
                knee_over_foot=knee_over_foot,
                extension_ratio=extension_ratio,
                fit_score=fit_score,
                mode=self.analysis_mode,
                position_goal=self.position_goal,
                fit_issues=fit_issues
            )
            
        except Exception as e:
            print(f"Error analyzing bike fit: {e}")
            return None


class AeroVisualizer:
    """Handles visualization of aero analysis"""
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.colors = {
            "bg": (18, 22, 30),
            "panel": (28, 34, 45),
            "accent": (255, 140, 40),
            "good": (60, 220, 120),
            "warn": (0, 215, 255),
            "bad": (40, 80, 255),
            "text": (240, 240, 240),
            "muted": (165, 175, 190)
        }

    def _draw_glass_panel(self, image, x1, y1, x2, y2, alpha=0.72):
        overlay = image.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), self.colors["panel"], -1)
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    def draw_title_bar(self, image, source_label: str, bike_type: str):
        """Draw top title/header bar"""
        h, w = image.shape[:2]
        self._draw_glass_panel(image, 0, 0, w, 56, 0.78)
        cv2.putText(image, "LIVE AERO ANALYZER", (16, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.95, self.colors["text"], 2)

        bike_name = {
            "road": "Road",
            "road_aero": "Road + Tribars",
            "tt_tri": "TT/Tri"
        }.get(bike_type, "Road")
        right_text = f"{source_label} | {bike_name}"
        text_size = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)[0]
        cv2.putText(image, right_text, (w - text_size[0] - 16, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.colors["muted"], 2)

    def draw_status_bar(self, image, paused: bool, metrics_scale: float, show_panel: bool):
        """Draw bottom status bar"""
        h, w = image.shape[:2]
        self._draw_glass_panel(image, 0, h - 40, w, h, 0.78)
        state_text = "PAUSED" if paused else "LIVE"
        state_color = self.colors["warn"] if paused else self.colors["good"]
        panel_text = "Panel ON" if show_panel else "Panel OFF"
        txt = f"{state_text}   |   {panel_text}   |   UI Scale {metrics_scale:.1f}x"
        cv2.putText(image, txt, (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, state_color, 2)
    
    def draw_controls_help(self, image, paused: bool):
        """Draw interactive controls help overlay"""
        h, w = image.shape[:2]
        
        self._draw_glass_panel(image, 10, h - 230, 640, h - 50, 0.76)
        
        cv2.putText(image, "CONTROLS", (24, h - 198),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.68, self.colors["text"], 2)
        
        controls = [
            f"SPACE  Pause/Play{'  [PAUSED]' if paused else ''}",
            "LEFT/RIGHT  Prev/Next frame (when paused)",
            "Trackbar  Jump to any video position",
            "+ / -  Resize metrics panel",
            "H  Show/Hide metrics panel",
            "?  Toggle this help",
            "Q or ESC  Exit"
        ]
        
        y = h - 165
        for control in controls:
            color = self.colors["warn"] if "PAUSED" in control else self.colors["muted"]
            cv2.putText(image, control, (20, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
            y += 26
        
    def draw_problem_areas(self, image, landmarks, problem_areas: List[str], h, w):
        """Highlight problem areas in red"""
        for problem in problem_areas:
            if problem == "back_too_high":
                # Highlight back
                left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
                left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
                right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
                
                points = np.array([
                    [int(left_shoulder.x * w), int(left_shoulder.y * h)],
                    [int(right_shoulder.x * w), int(right_shoulder.y * h)],
                    [int(right_hip.x * w), int(right_hip.y * h)],
                    [int(left_hip.x * w), int(left_hip.y * h)]
                ])
                
                overlay = image.copy()
                cv2.fillPoly(overlay, [points], (0, 0, 255))
                cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
                
            elif problem == "arms_too_wide":
                # Highlight arms
                for side in ['LEFT', 'RIGHT']:
                    shoulder = landmarks[getattr(self.mp_pose.PoseLandmark, f'{side}_SHOULDER').value]
                    elbow = landmarks[getattr(self.mp_pose.PoseLandmark, f'{side}_ELBOW').value]
                    wrist = landmarks[getattr(self.mp_pose.PoseLandmark, f'{side}_WRIST').value]
                    
                    cv2.line(image, 
                            (int(shoulder.x * w), int(shoulder.y * h)),
                            (int(elbow.x * w), int(elbow.y * h)),
                            (0, 0, 255), 8)
                    cv2.line(image,
                            (int(elbow.x * w), int(elbow.y * h)),
                            (int(wrist.x * w), int(wrist.y * h)),
                            (0, 0, 255), 8)
                    
            elif problem == "head_too_high":
                # Highlight head
                nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
                cv2.circle(image, (int(nose.x * w), int(nose.y * h)), 30, (0, 0, 255), -1)
                overlay = image.copy()
                cv2.circle(overlay, (int(nose.x * w), int(nose.y * h)), 30, (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.4, image, 0.6, 0, image)
    
    def draw_suggestions(self, image, metrics: AeroMetrics):
        """Draw suggestions on the frame"""
        suggestions = []
        
        if "back_too_high" in metrics.problem_areas:
            suggestions.append("⚠ Lower your back - get flatter!")
        if "back_too_low" in metrics.problem_areas:
            suggestions.append("⚠ Back angle too aggressive")
        if "arms_too_wide" in metrics.problem_areas:
            suggestions.append("⚠ Narrow your arms - elbows in!")
        if "head_too_high" in metrics.problem_areas:
            suggestions.append("⚠ Lower your head - look down!")
        if "shoulders_too_wide" in metrics.problem_areas:
            suggestions.append("⚠ Narrow your shoulders")
        
        if not suggestions:
            suggestions.append("✓ Good aero position!")

        panel_h = max(90, 38 + len(suggestions) * 30)
        self._draw_glass_panel(image, 12, 64, 560, 64 + panel_h, 0.7)
        cv2.putText(image, "LIVE FEEDBACK", (24, 92),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.colors["text"], 2)

        y_offset = 122
        for suggestion in suggestions:
            color = self.colors["good"] if "✓" in suggestion else self.colors["warn"]
            cv2.putText(image, suggestion, (24, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
            y_offset += 28

    def draw_fit_suggestions(self, image, bike_metrics: BikeMetrics):
        """Draw bike-fit-focused suggestions on the frame."""
        issue_map = {
            "saddle_too_high": "⚠ Sattel etwas tiefer probieren",
            "saddle_too_low": "⚠ Sattel etwas höher probieren",
            "too_aggressive_position": "⚠ Position sehr aggressiv - Hüftwinkel öffnen",
            "too_upright": "⚠ Position recht aufrecht - Front niedriger / länger testen",
            "arms_too_bent": "⚠ Cockpit evtl. zu kurz / eng",
            "arms_too_straight": "⚠ Cockpit evtl. zu lang / flach",
            "reach_too_short": "⚠ Reach wirkt kurz",
            "reach_too_long": "⚠ Reach wirkt lang",
            "bars_too_low": "⚠ Front / Pads wirken zu tief",
            "bars_too_high": "⚠ Front / Pads wirken zu hoch",
            "toes_too_dropped": "⚠ Fußspitze stark abgesenkt",
            "heels_too_dropped": "⚠ Ferse stark abgesenkt",
            "saddle_too_far_back": "⚠ Sattel eher zu weit hinten",
            "saddle_too_far_forward": "⚠ Sattel eher zu weit vorn",
            "position_not_stretched_enough": "⚠ Position könnte gestreckter sein",
            "position_too_stretched": "⚠ Position wirkt zu gestreckt",
            "back_too_flat_for_goal": "⚠ Rücken flacher als Zielprofil",
            "back_too_upright_for_goal": "⚠ Rücken aufrechter als Zielprofil"
        }

        suggestions = [issue_map[i] for i in bike_metrics.fit_issues[:4] if i in issue_map]
        if not suggestions:
            suggestions.append("✓ Bike fit liegt nah am gewählten Zielprofil")

        panel_h = max(110, 38 + len(suggestions) * 30)
        self._draw_glass_panel(image, 12, 64, 650, 64 + panel_h, 0.7)
        cv2.putText(image, "BIKE FIT FEEDBACK", (24, 92),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.colors["text"], 2)

        y_offset = 122
        for suggestion in suggestions:
            color = self.colors["good"] if "✓" in suggestion else self.colors["warn"]
            cv2.putText(image, suggestion, (24, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
            y_offset += 28
    
    def draw_metrics(self, image, metrics: Optional[AeroMetrics], cda: Optional[float], bike_metrics: Optional[BikeMetrics] = None,
                     bike_type: str = "road", scale: float = 1.0, analysis_mode: str = AnalysisMode.AERO):
        """Draw metrics overlay"""
        h, w = image.shape[:2]
        
        # Create semi-transparent panel (larger for bike fit data)
        base_height = 700 if analysis_mode == AnalysisMode.BIKEFIT else 550 if bike_metrics else 300
        base_width = 480
        panel_height = int(base_height * scale)
        panel_width = int(base_width * scale)
        self._draw_glass_panel(image, w - panel_width, 56, w, min(h - 44, panel_height + 56), 0.78)
        
        # Draw metrics (scaled)
        y_offset = int(92 * scale)
        font_scale = 0.68 * scale
        thickness = max(1, int(2 * scale))
        x_offset = w - panel_width + int(15 * scale)
        line_spacing_large = int(34 * scale)
        line_spacing_medium = int(30 * scale)
        line_spacing_small = int(27 * scale)
        
        # Bike type
        bike_name = {"road": "Road", "road_aero": "Road+Aero", "tt_tri": "TT/Tri"}.get(bike_type, "Road")
        cv2.putText(image, f"Bike: {bike_name}", (x_offset, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, font_scale, self.colors["accent"], thickness)
        y_offset += line_spacing_large
        
        panel_title = "BIKE FIT MODE" if analysis_mode == AnalysisMode.BIKEFIT else "AERO"
        cv2.putText(image, panel_title, (x_offset, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, font_scale, self.colors["text"], thickness)
        y_offset += line_spacing_medium

        if analysis_mode == AnalysisMode.BIKEFIT and bike_metrics:
            fit_score_color = self.colors["good"] if bike_metrics.fit_score > 85 else self.colors["warn"] if bike_metrics.fit_score > 65 else self.colors["bad"]
            cv2.putText(image, f"Fit Score: {bike_metrics.fit_score:.1f}/100", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, fit_score_color, thickness)
            y_offset += line_spacing_medium
            cv2.putText(image, f"Goal: {bike_metrics.position_goal.title()}", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_large
        elif metrics is not None and cda is not None:
            score = metrics.overall_score
            color = self.colors["good"] if score > 80 else self.colors["warn"] if score > 60 else self.colors["bad"]
            cv2.putText(image, f"Score: {score:.1f}/100", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
            y_offset += line_spacing_medium
            cv2.putText(image, f"CdA: {cda:.3f} m2", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small
            cv2.putText(image, f"Back: {metrics.back_angle:.1f}deg", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_large
        
        # Bike fit metrics
        if bike_metrics:
            cv2.putText(image, "BIKE FIT", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 210, 120), thickness)
            y_offset += line_spacing_medium
            
            # Knee angle with color coding
            knee_color = self.colors["good"] if 140 <= bike_metrics.knee_angle <= 150 else self.colors["warn"]
            cv2.putText(image, f"Knee: {bike_metrics.knee_angle:.0f}deg", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, knee_color, max(1, thickness - 1))
            y_offset += line_spacing_small
            
            # Hip angle
            cv2.putText(image, f"Hip: {bike_metrics.hip_angle:.0f}deg", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small
            
            # Elbow angle
            cv2.putText(image, f"Elbow: {bike_metrics.elbow_angle:.0f}deg", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small

            cv2.putText(image, f"Ankle: {bike_metrics.ankle_angle:.0f}deg", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small

            cv2.putText(image, f"Back: {bike_metrics.back_angle:.0f}deg", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small
            
            # Reach
            cv2.putText(image, f"Reach: {bike_metrics.reach:.2f}", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small
            
            # Stack
            cv2.putText(image, f"Stack: {bike_metrics.stack:.2f}", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small

            cv2.putText(image, f"Knee/Foot: {bike_metrics.knee_over_foot:.2f}", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small

            cv2.putText(image, f"Stretch: {bike_metrics.extension_ratio:.2f}", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small

            cv2.putText(image, f"Saddle H: {bike_metrics.saddle_height_ratio:.2f}", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_large
            
            # Fit issues
            if bike_metrics.fit_issues:
                cv2.putText(image, "FIT ISSUES:", (x_offset, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["bad"], thickness)
                y_offset += line_spacing_small
                
                issue_names = {
                    "saddle_too_high": "Sattel zu hoch",
                    "saddle_too_low": "Sattel zu tief",
                    "too_aggressive_position": "Zu aggressiv",
                    "too_upright": "Zu aufrecht",
                    "arms_too_bent": "Arme zu gebeugt",
                    "arms_too_straight": "Arme zu gestreckt",
                    "reach_too_short": "Reach zu kurz",
                    "reach_too_long": "Reach zu lang",
                    "bars_too_low": "Lenker zu tief",
                    "bars_too_high": "Lenker zu hoch",
                    "toes_too_dropped": "Fußspitze zu tief",
                    "heels_too_dropped": "Ferse zu tief",
                    "saddle_too_far_back": "Sattel zu weit hinten",
                    "saddle_too_far_forward": "Sattel zu weit vorn",
                    "position_not_stretched_enough": "Nicht gestreckt genug",
                    "position_too_stretched": "Zu stark gestreckt",
                    "back_too_flat_for_goal": "Zu flach fürs Ziel",
                    "back_too_upright_for_goal": "Zu aufrecht fürs Ziel"
                }
                
                for issue in bike_metrics.fit_issues[:5]:
                    issue_text = issue_names.get(issue, issue)
                    cv2.putText(image, f"! {issue_text}", (x_offset, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.2 * scale, self.colors["warn"], max(1, thickness - 1))
                    y_offset += int(32 * scale)
            else:
                cv2.putText(image, "Fit: GOOD!", (x_offset, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, self.colors["good"], thickness)
                y_offset += line_spacing_small

    def draw_side_dashboard(self, panel, source_label: str, bike_type: str, analysis_mode: str,
                            position_goal: str, paused: bool, metrics_scale: float,
                            metrics: Optional[AeroMetrics], bike_metrics: Optional[BikeMetrics],
                            cda: Optional[float], show_help: bool,
                            manual_offset_px: Optional[Tuple[int, int]] = None):
        """Draw all textual UI into a dedicated side panel (no overlays on video)."""
        h, w = panel.shape[:2]
        panel[:] = self.colors["bg"]

        ui_scale = max(0.7, min(2.2, metrics_scale))
        t_title = 0.78 * ui_scale
        t_sub = 0.52 * ui_scale
        t_section = 0.60 * ui_scale
        t_body = 0.52 * ui_scale
        t_small = 0.50 * ui_scale
        t_score = 0.72 * ui_scale
        th2 = max(1, int(2 * ui_scale))
        th1 = max(1, int(1 * ui_scale))
        row = int(24 * ui_scale)
        row_small = int(22 * ui_scale)

        # Header
        header_h = int(78 * ui_scale)
        self._draw_glass_panel(panel, 0, 0, w, header_h, 0.92)
        cv2.putText(panel, "AERO ANALYZER", (16, int(30 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, t_title, self.colors["text"], th2)
        cv2.putText(panel, source_label, (16, int(56 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, t_sub, self.colors["muted"], th1)

        bike_name = {"road": "Road", "road_aero": "Road + Tribars", "tt_tri": "TT/Tri"}.get(bike_type, bike_type)
        cv2.putText(panel, f"Bike: {bike_name}", (int(240 * ui_scale), int(56 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, t_sub, self.colors["accent"], th1)

        y = int(100 * ui_scale)
        status = "PAUSED" if paused else "LIVE"
        status_color = self.colors["warn"] if paused else self.colors["good"]
        cv2.putText(panel, f"Status: {status}", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58 * ui_scale, status_color, th2)
        cv2.putText(panel, f"UI Scale: {metrics_scale:.1f}x", (int(200 * ui_scale), y), cv2.FONT_HERSHEY_SIMPLEX, t_sub, self.colors["muted"], th1)
        y += int(34 * ui_scale)

        cv2.putText(panel, f"Mode: {analysis_mode} | Goal: {position_goal}", (16, y),
                   cv2.FONT_HERSHEY_SIMPLEX, t_sub, self.colors["text"], th1)
        y += int(34 * ui_scale)

        if manual_offset_px is not None and paused:
            mx, my = manual_offset_px
            cv2.putText(panel, f"Marker Offset: dx {mx:+d}px  dy {my:+d}px", (16, y),
                       cv2.FONT_HERSHEY_SIMPLEX, t_sub, self.colors["warn"], th1)
            y += int(34 * ui_scale)

        # Scores
        self._draw_glass_panel(panel, 10, y - int(22 * ui_scale), w - 10, y + int(78 * ui_scale), 0.78)
        if analysis_mode == AnalysisMode.BIKEFIT and bike_metrics is not None:
            fit_color = self.colors["good"] if bike_metrics.fit_score > 85 else self.colors["warn"] if bike_metrics.fit_score > 65 else self.colors["bad"]
            cv2.putText(panel, f"Fit Score: {bike_metrics.fit_score:.1f}/100", (20, y + int(8 * ui_scale)),
                       cv2.FONT_HERSHEY_SIMPLEX, t_score, fit_color, th2)
            if metrics is not None:
                cv2.putText(panel, f"Aero Score: {metrics.overall_score:.1f}/100", (20, y + int(36 * ui_scale)),
                           cv2.FONT_HERSHEY_SIMPLEX, t_sub, self.colors["muted"], th1)
        elif metrics is not None:
            score_color = self.colors["good"] if metrics.overall_score > 80 else self.colors["warn"] if metrics.overall_score > 60 else self.colors["bad"]
            cv2.putText(panel, f"Aero Score: {metrics.overall_score:.1f}/100", (20, y + int(8 * ui_scale)),
                       cv2.FONT_HERSHEY_SIMPLEX, t_score, score_color, th2)
            if cda is not None:
                cv2.putText(panel, f"CdA: {cda:.3f} m2", (20, y + int(36 * ui_scale)),
                           cv2.FONT_HERSHEY_SIMPLEX, t_sub, self.colors["muted"], th1)
        y += int(98 * ui_scale)

        # Metrics block
        self._draw_glass_panel(panel, 10, y - int(20 * ui_scale), w - 10, min(h - int(150 * ui_scale), y + int(230 * ui_scale)), 0.76)
        cv2.putText(panel, "METRICS", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_section, self.colors["text"], th2)
        y += int(30 * ui_scale)

        if metrics is not None:
            cv2.putText(panel, f"Back: {metrics.back_angle:.1f} deg", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_body, self.colors["text"], th1)
            y += row
            cv2.putText(panel, f"Arms: {metrics.arm_angle:.1f} deg", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_body, self.colors["text"], th1)
            y += row

        if bike_metrics is not None:
            cv2.putText(panel, f"Knee: {bike_metrics.knee_angle:.0f} deg", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_body, self.colors["text"], th1)
            y += row
            cv2.putText(panel, f"Hip: {bike_metrics.hip_angle:.0f} deg", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_body, self.colors["text"], th1)
            y += row
            cv2.putText(panel, f"Ankle: {bike_metrics.ankle_angle:.0f} deg", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_body, self.colors["text"], th1)
            y += row
            cv2.putText(panel, f"Reach: {bike_metrics.reach:.2f} | Stack: {bike_metrics.stack:.2f}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_small, self.colors["text"], th1)
            y += row

        # Suggestions
        y += int(8 * ui_scale)
        cv2.putText(panel, "FEEDBACK", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_section, self.colors["text"], th2)
        y += int(26 * ui_scale)

        suggestions = []
        if analysis_mode == AnalysisMode.BIKEFIT and bike_metrics is not None:
            issue_map = {
                "saddle_too_high": "Sattel tiefer",
                "saddle_too_low": "Sattel hoher",
                "reach_too_short": "Reach langer",
                "reach_too_long": "Reach kurzer",
                "bars_too_low": "Front hoher",
                "bars_too_high": "Front tiefer",
                "position_too_stretched": "Weniger gestreckt",
                "position_not_stretched_enough": "Etwas gestreckter"
            }
            for issue in bike_metrics.fit_issues[:5]:
                suggestions.append(issue_map.get(issue, issue.replace("_", " ")))
        elif metrics is not None:
            if "back_too_high" in metrics.problem_areas:
                suggestions.append("Back lower")
            if "arms_too_wide" in metrics.problem_areas:
                suggestions.append("Arms narrower")
            if "head_too_high" in metrics.problem_areas:
                suggestions.append("Head lower")

        if not suggestions:
            suggestions.append("Looks good")

        for s in suggestions[:6]:
            if y > h - int(90 * ui_scale):
                break
            cv2.putText(panel, f"- {s}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, t_small, self.colors["warn"], th1)
            y += row_small

        # Footer (always visible status + controls)
        footer_h = int(70 * ui_scale)
        self._draw_glass_panel(panel, 0, h - footer_h, w, h, 0.9)

        footer_status = f"Status: {status} | Scale: {metrics_scale:.1f}x"
        cv2.putText(panel, footer_status,
                   (10, h - int(40 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.44 * ui_scale, status_color, th1)
        cv2.putText(panel, "SPACE pause | Maus ziehen | <- -> step | +/- text | H | ? | Q",
                   (10, h - int(16 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.40 * ui_scale, self.colors["muted"], th1)

        # Optional extended help block
        if show_help:
            help_h = int(120 * ui_scale)
            y1 = max(0, h - footer_h - help_h)
            self._draw_glass_panel(panel, 0, y1, w, h - footer_h, 0.86)
            cv2.putText(panel, "HINTS:",
                       (10, y1 + int(24 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.48 * ui_scale, self.colors["text"], th1)
            cv2.putText(panel, "Use +/- to resize dashboard text. Press ? to hide this help.",
                       (10, y1 + int(52 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.40 * ui_scale, self.colors["muted"], th1)
            cv2.putText(panel, "Use H to hide/show side panel.",
                       (10, y1 + int(76 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.40 * ui_scale, self.colors["muted"], th1)
            cv2.putText(panel, "Paused: Punkt mit Maus ziehen | WASD verschieben | R reset.",
                       (10, y1 + int(98 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.40 * ui_scale, self.colors["muted"], th1)


def main():
    """Main application loop"""
    parser = argparse.ArgumentParser(description='Live Aero Analyzer - Analyze cycling position')
    parser.add_argument('-v', '--video', type=str, help='Path to video file (if not provided, uses webcam)')
    parser.add_argument('--youtube-url', type=str,
                        help='YouTube URL to download and analyze')
    parser.add_argument('-o', '--output', type=str, help='Path to save output video (optional)')
    parser.add_argument('--camera-index', type=int, default=0,
                        help='Camera index for live mode (use --list-cameras to find your iPhone / external camera)')
    parser.add_argument('--camera-url', type=str, default=None,
                        help='Optional IP camera / virtual camera URL for live mode')
    parser.add_argument('--list-cameras', action='store_true',
                        help='List available camera indices and exit')
    parser.add_argument('--camera-scan-max', type=int, default=10,
                        help='How many camera indices to probe when using --list-cameras')
    parser.add_argument('--mode', type=str, default='aero', choices=['aero', 'bikefit'],
                        help='Analysis mode: aero or bikefit')
    parser.add_argument('--position-goal', type=str, default='neutral', choices=['aero', 'neutral', 'endurance'],
                        help='Target fit posture for bikefit mode')
    parser.add_argument('-b', '--bike-type', type=str, default='road',
                        choices=['road', 'road_aero', 'tt_tri'],
                        help='Bike type: road (normal), road_aero (with tribars), tt_tri (TT/Triathlon)')
    parser.add_argument('-f', '--fps', type=int, default=None,
                        help='Video playback speed in FPS (e.g., 10 slow, 30 normal)')
    parser.add_argument('--start-percent', type=float, default=0.0,
                        help='Start position for video in percent (0-100), e.g. 50 for middle')
    parser.add_argument('--start-frame', type=int, default=None,
                        help='Start position by frame index (overrides --start-percent)')
    parser.add_argument('--analyze-every', type=int, default=1,
                        help='Run pose analysis every Nth frame for better performance (default: 1)')
    parser.add_argument('--process-scale', type=float, default=1.0,
                        help='Resize factor for analysis input, e.g. 0.7 for faster processing')
    parser.add_argument('--model-complexity', type=int, default=0, choices=[0, 1, 2],
                        help='MediaPipe model complexity (0 fastest, 2 most accurate)')
    args = parser.parse_args()

    args.analyze_every = max(1, args.analyze_every)
    args.process_scale = max(0.3, min(1.0, args.process_scale))
    temp_youtube_file = None

    if args.list_cameras:
        print("=" * 60)
        print("AVAILABLE CAMERAS")
        print("=" * 60)
        available_cameras = list_available_cameras(args.camera_scan_max)
        if available_cameras:
            for camera_index in available_cameras:
                print(f"Camera index {camera_index}")
            print("\nTip: On macOS, iPhone Continuity Camera often appears as index 1 or 2.")
            print("Example: python aero_analyzer.py --camera-index 1")
        else:
            print("No cameras detected.")
        return

    print("=" * 60)
    print("LIVE AERO ANALYZER")
    print("=" * 60)

    if args.youtube_url:
        print(f"Downloading YouTube video: {args.youtube_url}")
        try:
            temp_youtube_file = download_youtube_video(args.youtube_url)
        except Exception as e:
            print(f"Error: Failed to download YouTube video ({e})")
            return
        print(f"Downloaded to temporary file: {temp_youtube_file}")
        print(f"Analyzing video: {temp_youtube_file}")
        cap = cv2.VideoCapture(temp_youtube_file)
        is_webcam = False
        camera_label = "YouTube Video"
    elif args.video:
        print(f"Analyzing video: {args.video}")
        cap = cv2.VideoCapture(args.video)
        is_webcam = False
        camera_label = "Video File"
    else:
        print("Position yourself on your bike in front of the webcam")
        print("Best view: Side profile (90° angle to camera)")
        if args.camera_url:
            print(f"Using camera URL: {args.camera_url}")
            cap = cv2.VideoCapture(args.camera_url)
            camera_label = "Network Camera"
        else:
            print(f"Using camera index: {args.camera_index}")
            cap = open_camera_capture(args.camera_index)
            camera_label = f"Camera {args.camera_index}"
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        is_webcam = True

    if not cap.isOpened():
        print("Error: Could not open video source")
        return

    bike_names = {"road": "Normal Road Bike", "road_aero": "Road Bike with Tribars", "tt_tri": "TT/Triathlon Bike"}
    print(f"Bike Type: {bike_names.get(args.bike_type, 'Road')}")
    print(f"Mode: {args.mode} | Position goal: {args.position_goal}")
    print(f"Model complexity: {args.model_complexity} | Analyze every: {args.analyze_every} | Process scale: {args.process_scale:.2f}")

    wait_time_ms = 1
    if args.fps and not is_webcam:
        wait_time_ms = int(1000 / max(1, args.fps))
        print(f"Playback: {args.fps} FPS ({wait_time_ms} ms/frame)")

    analyzer = PoseAnalyzer(
        bike_type=args.bike_type,
        model_complexity=args.model_complexity,
        analysis_mode=args.mode,
        position_goal=args.position_goal
    )
    visualizer = AeroVisualizer()

    window_name = 'Live Aero Analyzer'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
    current_frame_idx = 0

    ui_state = {
        "seek_request": None,
        "ignore_trackbar": False,
        "trackbar_enabled": False
    }

    def on_seek_trackbar(pos):
        if ui_state["ignore_trackbar"]:
            return
        ui_state["seek_request"] = int(pos)

    if not is_webcam and total_frames > 1:
        cv2.createTrackbar("Frame", window_name, 0, total_frames - 1, on_seek_trackbar)
        ui_state["trackbar_enabled"] = True

        if args.start_frame is not None:
            ui_state["seek_request"] = max(0, min(total_frames - 1, args.start_frame))
        else:
            start_percent = max(0.0, min(100.0, args.start_percent))
            if start_percent > 0:
                ui_state["seek_request"] = int((start_percent / 100.0) * (total_frames - 1))

    video_writer = None
    if args.output:
        out_fps = int(cap.get(cv2.CAP_PROP_FPS)) if not is_webcam else 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(args.output, fourcc, out_fps, (width, height))
        print(f"✓ Saving output to: {args.output}")

    print("\nControls: SPACE pause | ←/→ frame step (paused) | Maus: Punkt ziehen (paused) | WASD Marker verschieben (paused) | R reset | Trackbar seek | +/- UI scale | h panel | ? help | q/ESC quit")
    print("\nAnalyzing your position...\n")

    paused = False
    show_panel = True
    show_help = True
    metrics_scale = 1.0
    frame_step = 0

    last_landmarks = None
    base_landmark_snapshot = None
    last_metrics = None
    last_bike_metrics = None
    last_cda = None
    analysis_counter = 0
    manual_offset_x = 0.0
    manual_offset_y = 0.0
    manual_adjust_dirty = False

    raw_frame = None

    mouse_state = {
        "dragging": False,
        "selected_idx": None,
        "frame_w": 0,
        "frame_h": 0,
        "select_radius_px": 20
    }

    def on_mouse(event, x, y, flags, param):
        nonlocal manual_adjust_dirty, base_landmark_snapshot, manual_offset_x, manual_offset_y

        if not paused or is_webcam or last_landmarks is None:
            return

        fw = mouse_state["frame_w"]
        fh = mouse_state["frame_h"]
        if fw <= 0 or fh <= 0:
            return

        # Ignore side dashboard area; only edit points on the rider video.
        if x < 0 or x >= fw or y < 0 or y >= fh:
            if event == cv2.EVENT_LBUTTONUP:
                mouse_state["dragging"] = False
            return

        def nearest_landmark(px, py):
            best_i = None
            best_d2 = 10**12
            max_d2 = mouse_state["select_radius_px"] ** 2
            for i, lm in enumerate(last_landmarks):
                lx = int(lm.x * fw)
                ly = int(lm.y * fh)
                d2 = (lx - px) ** 2 + (ly - py) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_i = i
            if best_i is not None and best_d2 <= max_d2:
                return best_i
            return None

        if event == cv2.EVENT_LBUTTONDOWN:
            idx = nearest_landmark(x, y)
            if idx is not None:
                mouse_state["selected_idx"] = idx
                mouse_state["dragging"] = True
        elif event == cv2.EVENT_MOUSEMOVE and mouse_state["dragging"] and mouse_state["selected_idx"] is not None:
            idx = mouse_state["selected_idx"]
            last_landmarks[idx].x = max(0.0, min(1.0, x / max(1, fw)))
            last_landmarks[idx].y = max(0.0, min(1.0, y / max(1, fh)))
            # Keep this as the new baseline for optional global WASD offset.
            base_landmark_snapshot = analyzer.landmark_snapshot(last_landmarks)
            manual_offset_x = 0.0
            manual_offset_y = 0.0
            manual_adjust_dirty = True
        elif event == cv2.EVENT_LBUTTONUP:
            mouse_state["dragging"] = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            mouse_state["selected_idx"] = None
            mouse_state["dragging"] = False

    cv2.setMouseCallback(window_name, on_mouse)

    while cap.isOpened():
        got_new_frame = False

        if is_webcam:
            ret, raw_frame = cap.read()
            if not ret:
                break
            got_new_frame = True
        else:
            if ui_state["seek_request"] is not None:
                target = int(max(0, min(total_frames - 1, ui_state["seek_request"])))
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                ui_state["seek_request"] = None

            if (not paused) or (raw_frame is None) or (frame_step != 0):
                if paused and frame_step != 0:
                    now_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                    if frame_step < 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, now_pos - 2))
                    else:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, min(total_frames - 1, now_pos))
                ret, raw_frame = cap.read()
                frame_step = 0
                if not ret:
                    print("\n✓ Video analysis complete")
                    break
                got_new_frame = True
                current_frame_idx = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)

        frame = raw_frame.copy()

        if is_webcam:
            frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape
        mouse_state["frame_w"] = w
        mouse_state["frame_h"] = h

        if got_new_frame:
            analysis_counter += 1
            force_analysis = paused and not is_webcam
            do_analysis = (analysis_counter % args.analyze_every == 0) or (last_metrics is None) or force_analysis

            if do_analysis:
                if args.process_scale < 1.0:
                    proc = cv2.resize(frame, None, fx=args.process_scale, fy=args.process_scale, interpolation=cv2.INTER_LINEAR)
                else:
                    proc = frame

                rgb_frame = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
                results = analyzer.pose.process(rgb_frame)

                if results.pose_landmarks:
                    base_landmark_snapshot = analyzer.landmark_snapshot(results.pose_landmarks.landmark)
                    manual_offset_x = 0.0
                    manual_offset_y = 0.0
                    manual_adjust_dirty = False
                    last_landmarks = results.pose_landmarks.landmark
                    last_metrics = analyzer.analyze_position(last_landmarks)
                    last_bike_metrics = analyzer.analyze_bike_fit(last_landmarks)
                    last_cda = analyzer.estimate_cda(last_metrics) if last_metrics else None
                else:
                    base_landmark_snapshot = None
                    last_landmarks = None
                    last_metrics = None
                    last_bike_metrics = None
                    last_cda = None

        if (not got_new_frame) and manual_adjust_dirty and base_landmark_snapshot is not None:
            last_landmarks = analyzer.landmarks_from_snapshot(base_landmark_snapshot, manual_offset_x, manual_offset_y)
            last_metrics = analyzer.analyze_position(last_landmarks)
            last_bike_metrics = analyzer.analyze_bike_fit(last_landmarks)
            last_cda = analyzer.estimate_cda(last_metrics) if last_metrics else None
            manual_adjust_dirty = False

        if last_landmarks is not None:
            analyzer.mp_drawing.draw_landmarks(
                frame,
                type('obj', (object,), {'landmark': last_landmarks})(),
                analyzer.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=analyzer.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                connection_drawing_spec=analyzer.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

            if last_metrics is not None:
                visualizer.draw_problem_areas(frame, last_landmarks, last_metrics.problem_areas, h, w)

            if paused and mouse_state["selected_idx"] is not None:
                idx = mouse_state["selected_idx"]
                if 0 <= idx < len(last_landmarks):
                    sx = int(last_landmarks[idx].x * w)
                    sy = int(last_landmarks[idx].y * h)
                    cv2.circle(frame, (sx, sy), 14, (0, 220, 255), 2)
                    cv2.circle(frame, (sx, sy), 4, (0, 220, 255), -1)
        else:
            cv2.putText(frame, "No pose detected",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        if ui_state["trackbar_enabled"] and total_frames > 1:
            ui_state["ignore_trackbar"] = True
            cv2.setTrackbarPos("Frame", window_name, current_frame_idx)
            ui_state["ignore_trackbar"] = False

        source_label = camera_label if is_webcam else f"VIDEO {current_frame_idx + 1}/{max(1, total_frames)}"

        panel_width = 560
        side_panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
        visualizer.draw_side_dashboard(
            side_panel,
            source_label=source_label,
            bike_type=args.bike_type,
            analysis_mode=args.mode,
            position_goal=args.position_goal,
            paused=paused,
            metrics_scale=metrics_scale,
            metrics=last_metrics,
            bike_metrics=last_bike_metrics,
            cda=last_cda,
            show_help=show_help,
            manual_offset_px=(int(round(manual_offset_x * w)), int(round(manual_offset_y * h))) if paused and base_landmark_snapshot is not None else None
        )

        display_frame = np.hstack([frame, side_panel]) if show_panel else frame

        if video_writer is not None and not paused and got_new_frame:
            video_writer.write(frame)

        cv2.imshow(window_name, display_frame)

        key = cv2.waitKeyEx(0 if paused else wait_time_ms)

        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            paused = not paused
        elif key in (81, 2424832):
            if paused and not is_webcam:
                frame_step = -1
        elif key in (83, 2555904):
            if paused and not is_webcam:
                frame_step = 1
        elif key in (ord('+'), ord('=')):
            metrics_scale = min(2.0, metrics_scale + 0.1)
        elif key in (ord('-'), ord('_')):
            metrics_scale = max(0.5, metrics_scale - 0.1)
        elif key in (ord('h'), ord('H')):
            show_panel = not show_panel
        elif key == ord('?'):
            show_help = not show_help
        elif key in (ord('a'), ord('A')):
            if paused and not is_webcam and base_landmark_snapshot is not None:
                manual_offset_x = max(-0.2, min(0.2, manual_offset_x - (2.0 / max(1, w))))
                manual_adjust_dirty = True
        elif key in (ord('d'), ord('D')):
            if paused and not is_webcam and base_landmark_snapshot is not None:
                manual_offset_x = max(-0.2, min(0.2, manual_offset_x + (2.0 / max(1, w))))
                manual_adjust_dirty = True
        elif key in (ord('w'), ord('W')):
            if paused and not is_webcam and base_landmark_snapshot is not None:
                manual_offset_y = max(-0.2, min(0.2, manual_offset_y - (2.0 / max(1, h))))
                manual_adjust_dirty = True
        elif key in (ord('s'), ord('S')):
            if paused and not is_webcam and base_landmark_snapshot is not None:
                manual_offset_y = max(-0.2, min(0.2, manual_offset_y + (2.0 / max(1, h))))
                manual_adjust_dirty = True
        elif key in (ord('r'), ord('R')):
            if paused and base_landmark_snapshot is not None:
                manual_offset_x = 0.0
                manual_offset_y = 0.0
                manual_adjust_dirty = True

    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"✓ Output saved to: {args.output}")
    cv2.destroyAllWindows()
    analyzer.pose.close()

    if temp_youtube_file:
        try:
            if os.path.exists(temp_youtube_file):
                os.remove(temp_youtube_file)
            temp_dir = os.path.dirname(temp_youtube_file)
            if os.path.isdir(temp_dir) and temp_dir.startswith(tempfile.gettempdir()):
                os.rmdir(temp_dir)
        except Exception:
            pass

    print("\n✓ Session ended")


if __name__ == "__main__":
    main()
