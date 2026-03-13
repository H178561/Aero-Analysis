"""
Live Aero Analyzer - Professional Web UI
Modern interactive interface for bike position analysis
"""

import gradio as gr
import cv2
import mediapipe as mp
import numpy as np
import math
from pathlib import Path
import tempfile
from typing import Optional, Tuple
import time

# Import classes from main analyzer
import sys
sys.path.insert(0, str(Path(__file__).parent))
from aero_analyzer import (
    AeroMetrics, BikeMetrics, BikeType, PoseAnalyzer, AeroVisualizer
)


class AeroAnalyzerUI:
    """Professional UI for Aero Analyzer"""
    
    def __init__(self):
        self.analyzer = None
        self.visualizer = AeroVisualizer()
        self.current_bike_type = "road"
        
    def process_video(
        self,
        video_file,
        bike_type: str,
        playback_speed: int,
        show_panel: bool,
        show_skeleton: bool,
        show_problems: bool,
        metrics_scale: float,
        progress=gr.Progress()
    ):
        """Process video and return analyzed video"""
        
        if video_file is None:
            return None, "⚠️ Bitte Video hochladen!"
        
        # Initialize analyzer with bike type
        self.analyzer = PoseAnalyzer(bike_type=bike_type)
        self.current_bike_type = bike_type
        
        # Open video
        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            return None, "❌ Fehler beim Öffnen des Videos"
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create temporary output file
        output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        progress(0, desc="🚴 Analysiere Video...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            progress(frame_count / total_frames, desc=f"Frame {frame_count}/{total_frames}")
            
            h, w, _ = frame.shape
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process pose
            results = self.analyzer.pose.process(rgb_frame)
            
            if results.pose_landmarks:
                # Draw skeleton if enabled
                if show_skeleton:
                    self.analyzer.mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        self.analyzer.mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=self.analyzer.mp_drawing.DrawingSpec(
                            color=(0, 255, 0), thickness=2, circle_radius=2
                        ),
                        connection_drawing_spec=self.analyzer.mp_drawing.DrawingSpec(
                            color=(255, 255, 255), thickness=2
                        )
                    )
                
                # Analyze position
                metrics = self.analyzer.analyze_position(results.pose_landmarks.landmark)
                bike_metrics = self.analyzer.analyze_bike_fit(results.pose_landmarks.landmark)
                
                if metrics:
                    cda = self.analyzer.estimate_cda(metrics)
                    
                    # Draw problem areas if enabled
                    if show_problems:
                        self.visualizer.draw_problem_areas(
                            frame, 
                            results.pose_landmarks.landmark,
                            metrics.problem_areas,
                            h, w
                        )
                    
                    # Draw suggestions
                    self.visualizer.draw_suggestions(frame, metrics)
                    
                    # Draw metrics panel if enabled
                    if show_panel:
                        self.visualizer.draw_metrics(
                            frame, metrics, cda, bike_metrics, 
                            bike_type, metrics_scale
                        )
            
            out.write(frame)
        
        cap.release()
        out.release()
        self.analyzer.pose.close()
        
        # Calculate statistics
        bike_names = {
            "road": "Rennrad",
            "road_aero": "Rennrad mit Tribars",
            "tt_tri": "TT/Triathlon"
        }
        
        stats = f"""
        ✅ **Analyse abgeschlossen!**
        
        📊 **Video Info:**
        - Frames: {total_frames}
        - FPS: {fps}
        - Auflösung: {width}x{height}
        - Bike Typ: {bike_names.get(bike_type, bike_type)}
        
        💡 **Tipp:** Nutze die Controls um das Video Frame-für-Frame zu analysieren!
        """
        
        return output_path, stats
    
    def process_webcam(
        self,
        bike_type: str,
        show_panel: bool,
        show_skeleton: bool,
        metrics_scale: float
    ):
        """Process webcam feed (generator for real-time)"""
        
        # This would need real-time processing
        # For now, return a placeholder
        return None


def create_interface():
    """Create Gradio interface"""
    
    analyzer_ui = AeroAnalyzerUI()
    
    # Custom CSS for modern look
    custom_css = """
    .gradio-container {
        font-family: 'Inter', sans-serif;
    }
    .main-title {
        text-align: center;
        color: #2563eb;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 0.5em;
    }
    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 1.2em;
        margin-bottom: 2em;
    }
    """
    
    with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            <div class="main-title">🚴 Live Aero Analyzer</div>
            <div class="subtitle">Professionelle Aerodynamik & Bike Fit Analyse</div>
            """
        )
        
        with gr.Tabs():
            # Video Analysis Tab
            with gr.Tab("📹 Video Analyse"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Einstellungen")
                        
                        video_input = gr.Video(
                            label="Video hochladen",
                            sources=["upload"]
                        )
                        
                        bike_type = gr.Radio(
                            choices=[
                                ("🚴 Normales Rennrad", "road"),
                                ("🏃 Rennrad mit Tribars", "road_aero"),
                                ("⚡ TT/Triathlon Bike", "tt_tri")
                            ],
                            value="road",
                            label="Bike Typ"
                        )
                        
                        with gr.Accordion("🎨 Anzeige Optionen", open=True):
                            show_panel = gr.Checkbox(
                                value=True,
                                label="📊 Metriken Panel anzeigen"
                            )
                            show_skeleton = gr.Checkbox(
                                value=True,
                                label="🦴 Skelett anzeigen"
                            )
                            show_problems = gr.Checkbox(
                                value=True,
                                label="🔴 Problemzonen markieren"
                            )
                            metrics_scale = gr.Slider(
                                minimum=0.5,
                                maximum=2.0,
                                value=1.0,
                                step=0.1,
                                label="📏 Metriken Größe"
                            )
                        
                        with gr.Accordion("⚡ Performance", open=False):
                            playback_speed = gr.Slider(
                                minimum=5,
                                maximum=60,
                                value=30,
                                step=5,
                                label="🎬 Playback FPS (für Output)"
                            )
                        
                        analyze_btn = gr.Button(
                            "🚀 Video Analysieren",
                            variant="primary",
                            size="lg"
                        )
                    
                    with gr.Column(scale=2):
                        gr.Markdown("### 🎥 Analysiertes Video")
                        video_output = gr.Video(label="Ergebnis")
                        stats_output = gr.Markdown()
                
                # Connect button
                analyze_btn.click(
                    fn=analyzer_ui.process_video,
                    inputs=[
                        video_input,
                        bike_type,
                        playback_speed,
                        show_panel,
                        show_skeleton,
                        show_problems,
                        metrics_scale
                    ],
                    outputs=[video_output, stats_output]
                )
            
            # Webcam Tab
            with gr.Tab("📷 Live Webcam"):
                gr.Markdown(
                    """
                    ### 🎥 Live Analyse (Experimentell)
                    
                    ⚠️ **Hinweis:** Für Live-Webcam-Analyse nutze bitte das Original-Programm:
                    ```bash
                    python aero_analyzer.py
                    ```
                    
                    Die Web-UI ist optimiert für Video-Analyse mit erweiterten Features!
                    """
                )
            
            # Info Tab
            with gr.Tab("ℹ️ Info & Hilfe"):
                gr.Markdown(
                    """
                    # 📖 Anleitung
                    
                    ## 🚀 Schnellstart
                    
                    1. **Video hochladen** - Lade dein Bike-Video hoch
                    2. **Bike Typ wählen** - Wähle deinen Bike-Typ für optimale Fit-Parameter
                    3. **Einstellungen anpassen** - Passe Anzeige nach deinen Wünschen an
                    4. **Analysieren** - Klicke auf "Video Analysieren"
                    5. **Ergebnis anschauen** - Schaue dir das analysierte Video mit allen Metriken an
                    
                    ## 📊 Metriken Erklärung
                    
                    ### Aerodynamik
                    - **Aero Score** (0-100): Gesamtwertung der Position
                    - **CdA**: Luftwiderstandsbeiwert × Fläche (niedriger = besser)
                    - **Back Angle**: Rückenwinkel (optimal ~10° für Aero)
                    
                    ### Bike Fit
                    - **Knee Angle**: Kniewinkel am unteren Totpunkt (140-150° optimal)
                    - **Hip Angle**: Hüftwinkel (zeigt Aggressivität der Position)
                    - **Elbow Angle**: Ellbogenwinkel
                    - **Reach**: Horizontale Distanz Sattel-Lenker
                    - **Stack**: Vertikale Distanz Sattel-Lenker
                    
                    ## 🎯 Bike Typen
                    
                    ### 🚴 Normales Rennrad
                    - Aufrechte Position
                    - Rücken: 20-35°
                    - Ellbogen: 140-160°
                    
                    ### 🏃 Rennrad mit Tribars
                    - Aerodynamische Position
                    - Rücken: 10-20°
                    - Ellbogen: 80-100°
                    
                    ### ⚡ TT/Triathlon Bike
                    - Sehr aggressive Aero-Position
                    - Rücken: 5-15°
                    - Ellbogen: 80-100°
                    
                    ## 🔴 Problemzonen
                    
                    Rote Markierungen zeigen Bereiche, die deinen Luftwiderstand erhöhen:
                    - **Roter Rücken**: Zu hoch, flacher werden
                    - **Rote Arme**: Zu breit, Ellbogen näher ran
                    - **Roter Kopf**: Zu hoch, Blick mehr nach unten
                    
                    ## 💡 Tipps für beste Ergebnisse
                    
                    1. **Kamera-Winkel**: Seitliche Aufnahme (90° zum Bike) ist am besten
                    2. **Beleuchtung**: Gute, gleichmäßige Beleuchtung
                    3. **Kleidung**: Enganliegende Kleidung für bessere Erkennung
                    4. **Ganzer Körper**: Stelle sicher, dass der ganze Körper sichtbar ist
                    5. **Mehrere Positionen**: Teste verschiedene Positionen und vergleiche
                    
                    ## ⚙️ Technische Details
                    
                    - **Pose Detection**: MediaPipe AI
                    - **CdA Schätzung**: Relative Werte (nicht absolut)
                    - **Bike Fit**: Basierend auf professionellen Fitting-Standards
                    - **Echtzeit-Verarbeitung**: ~30 FPS je nach Hardware
                    
                    ---
                    
                    Made with ❤️ for cyclists
                    """
                )
        
    return demo


if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
