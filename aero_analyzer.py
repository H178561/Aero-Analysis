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
from dataclasses import dataclass
from typing import List, Tuple, Optional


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
    shoulder_to_hand_reach: float  # Normalized distance
    hip_to_hand_reach: float  # Normalized distance
    saddle_height_ratio: float  # Hip height to estimated pedal position
    stack: float  # Vertical distance from saddle to bars (normalized)
    reach: float  # Horizontal distance from saddle to bars (normalized)
    fit_issues: List[str]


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


class PoseAnalyzer:
    """Analyzes cycling position from pose landmarks"""
    
    def __init__(self, bike_type: str = BikeType.ROAD, model_complexity: int = 0):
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
        
        # Reference values for optimal aero position
        self.optimal_back_angle = 10  # degrees from horizontal
        self.optimal_torso_angle = 5
        self.optimal_arm_angle = 90  # degrees at elbow
        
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
            
            # Estimate saddle height ratio (hip to lowest foot position)
            ankle_avg_y = max(left_ankle.y, right_ankle.y)  # Lowest foot
            saddle_height_ratio = abs(hip_avg_y - ankle_avg_y) / (body_height + 0.01)
            
            # Identify fit issues
            fit_issues = []
            optimal = self.optimal_params
            
            if knee_angle < optimal['knee_angle'][0]:
                fit_issues.append("saddle_too_high")
            elif knee_angle > optimal['knee_angle'][1]:
                fit_issues.append("saddle_too_low")
            
            if hip_angle < optimal['hip_angle'][0]:
                fit_issues.append("too_aggressive_position")
            elif hip_angle > optimal['hip_angle'][1]:
                fit_issues.append("too_upright")
            
            if elbow_angle < optimal['elbow_angle'][0]:
                fit_issues.append("arms_too_bent")
            elif elbow_angle > optimal['elbow_angle'][1]:
                fit_issues.append("arms_too_straight")
            
            if reach < optimal['reach_ratio'][0]:
                fit_issues.append("reach_too_short")
            elif reach > optimal['reach_ratio'][1]:
                fit_issues.append("reach_too_long")
            
            if stack < optimal['stack_ratio'][0]:
                fit_issues.append("bars_too_low")
            elif stack > optimal['stack_ratio'][1]:
                fit_issues.append("bars_too_high")
            
            return BikeMetrics(
                knee_angle=knee_angle,
                hip_angle=hip_angle,
                elbow_angle=elbow_angle,
                shoulder_to_hand_reach=shoulder_to_hand,
                hip_to_hand_reach=hip_to_hand,
                saddle_height_ratio=saddle_height_ratio,
                stack=stack,
                reach=reach,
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
    
    def draw_metrics(self, image, metrics: AeroMetrics, cda: float, bike_metrics: Optional[BikeMetrics] = None, bike_type: str = "road", scale: float = 1.0):
        """Draw metrics overlay"""
        h, w = image.shape[:2]
        
        # Create semi-transparent panel (larger for bike fit data)
        base_height = 550 if bike_metrics else 300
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
        
        # Aero metrics
        cv2.putText(image, "AERO", (x_offset, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, font_scale, self.colors["text"], thickness)
        y_offset += line_spacing_medium
        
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
            
            # Reach
            cv2.putText(image, f"Reach: {bike_metrics.reach:.2f}", (x_offset, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1 * scale, self.colors["text"], max(1, thickness - 1))
            y_offset += line_spacing_small
            
            # Stack
            cv2.putText(image, f"Stack: {bike_metrics.stack:.2f}", (x_offset, y_offset),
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
                    "bars_too_high": "Lenker zu hoch"
                }
                
                for issue in bike_metrics.fit_issues[:3]:  # Show max 3
                    issue_text = issue_names.get(issue, issue)
                    cv2.putText(image, f"! {issue_text}", (x_offset, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.2 * scale, self.colors["warn"], max(1, thickness - 1))
                    y_offset += int(32 * scale)
            else:
                cv2.putText(image, "Fit: GOOD!", (x_offset, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, self.colors["good"], thickness)
                y_offset += line_spacing_small


def main():
    """Main application loop"""
    parser = argparse.ArgumentParser(description='Live Aero Analyzer - Analyze cycling position')
    parser.add_argument('-v', '--video', type=str, help='Path to video file (if not provided, uses webcam)')
    parser.add_argument('-o', '--output', type=str, help='Path to save output video (optional)')
    parser.add_argument('--camera-index', type=int, default=0,
                        help='Camera index for live mode (use --list-cameras to find your iPhone / external camera)')
    parser.add_argument('--camera-url', type=str, default=None,
                        help='Optional IP camera / virtual camera URL for live mode')
    parser.add_argument('--list-cameras', action='store_true',
                        help='List available camera indices and exit')
    parser.add_argument('--camera-scan-max', type=int, default=10,
                        help='How many camera indices to probe when using --list-cameras')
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

    if args.video:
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
    print(f"Model complexity: {args.model_complexity} | Analyze every: {args.analyze_every} | Process scale: {args.process_scale:.2f}")

    wait_time_ms = 1
    if args.fps and not is_webcam:
        wait_time_ms = int(1000 / max(1, args.fps))
        print(f"Playback: {args.fps} FPS ({wait_time_ms} ms/frame)")

    analyzer = PoseAnalyzer(bike_type=args.bike_type, model_complexity=args.model_complexity)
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

    print("\nControls: SPACE pause | ←/→ frame step (paused) | Trackbar seek | +/- UI scale | h panel | ? help | q/ESC quit")
    print("\nAnalyzing your position...\n")

    paused = False
    show_panel = True
    show_help = True
    metrics_scale = 1.0
    frame_step = 0

    last_landmarks = None
    last_metrics = None
    last_bike_metrics = None
    last_cda = None
    analysis_counter = 0

    raw_frame = None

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
                    last_landmarks = results.pose_landmarks.landmark
                    last_metrics = analyzer.analyze_position(last_landmarks)
                    last_bike_metrics = analyzer.analyze_bike_fit(last_landmarks)
                    last_cda = analyzer.estimate_cda(last_metrics) if last_metrics else None
                else:
                    last_landmarks = None
                    last_metrics = None
                    last_bike_metrics = None
                    last_cda = None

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
                visualizer.draw_suggestions(frame, last_metrics)
                if show_panel and last_cda is not None:
                    visualizer.draw_metrics(frame, last_metrics, last_cda, last_bike_metrics, args.bike_type, metrics_scale)
        else:
            cv2.putText(frame, "No pose detected - position yourself in view",
                        (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if ui_state["trackbar_enabled"] and total_frames > 1:
            ui_state["ignore_trackbar"] = True
            cv2.setTrackbarPos("Frame", window_name, current_frame_idx)
            ui_state["ignore_trackbar"] = False

        source_label = camera_label if is_webcam else f"VIDEO {current_frame_idx + 1}/{max(1, total_frames)}"
        visualizer.draw_title_bar(frame, source_label, args.bike_type)
        visualizer.draw_status_bar(frame, paused, metrics_scale, show_panel)

        if show_help:
            visualizer.draw_controls_help(frame, paused)

        if video_writer is not None and not paused and got_new_frame:
            video_writer.write(frame)

        cv2.imshow(window_name, frame)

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

    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"✓ Output saved to: {args.output}")
    cv2.destroyAllWindows()
    analyzer.pose.close()
    print("\n✓ Session ended")


if __name__ == "__main__":
    main()
