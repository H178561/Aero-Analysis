# Live Aero Analyzer 🚴‍♂️💨

Real-time aerodynamic position analysis for cycling using webcam and AI pose detection.

## Features

- **Live Pose Detection**: Tracks your body position in real-time using MediaPipe
- **Aero Scoring**: Rates your position from 0-100 based on aerodynamic efficiency
- **CdA Estimation**: Provides relative CdA estimates for position comparison
- **Visual Feedback**: Highlights problem areas in RED on your body
- **Smart Suggestions**: Real-time tips to improve your position
- **Key Metrics**: Back angle, arm angle, head position analysis

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the analyzer:
```bash
python aero_analyzer.py
```

## How to Use

1. **Setup**: Position your bike trainer or bike in front of your webcam
2. **Angle**: Best results with side profile view (camera at 90° to your bike)
3. **Lighting**: Ensure good lighting for accurate pose detection
4. **Get on bike**: Mount your bike and get into your aero position
5. **Analyze**: Watch real-time feedback and make adjustments
6. **Quit**: Press 'q' to exit

## What It Analyzes

- **Back Angle**: Optimal ~10° from horizontal (flat back)
- **Arm Position**: Narrow arms, ~90° at elbows
- **Head Position**: Low and tucked, not raised
- **Frontal Area**: Overall body compactness
- **Shoulder Width**: Narrowness of upper body

## Visual Indicators

- **Green skeleton**: Your detected pose
- **Red highlights**: Problem areas causing drag
- **Yellow text**: Suggestions for improvement
- **Metrics panel**: Real-time scores and angles

## Understanding CdA

The CdA (Coefficient of Drag × Area) values are **relative estimates** for comparing positions:
- Lower CdA = More aerodynamic
- Typical range: 0.20-0.50 m²
- Use for comparison, not absolute measurements
- Real CdA requires wind tunnel or power testing

## Tips for Best Results

1. Side view works best for back angle analysis
2. Wear form-fitting clothing for better detection
3. Ensure full body is visible in frame
4. Compare different positions over time
5. Focus on one change at a time

## Optimal Aero Position

- Flat back (~10° from horizontal)
- Narrow arms with elbows bent ~90°
- Head low and looking down
- Shoulders narrow and relaxed
- Hips rotated forward

## Controls

- **q**: Quit the application

## Requirements

- Python 3.8+
- Webcam
- Good lighting
- ~1-2m distance from camera

## Troubleshooting

**No pose detected**: 
- Move closer/further from camera
- Improve lighting
- Ensure full body visible

**Jittery readings**:
- Stabilize your position
- Improve lighting conditions
- Check camera quality

**Low score despite good position**:
- Adjust camera angle to pure side view
- Ensure shoulders are aligned with camera
- Refine small adjustments over time

## Limitations

- Single camera = 2D analysis only
- CdA values are estimates, not exact
- Best for relative comparison
- Requires good lighting
- Side view recommended

---

**Note**: This tool provides relative aerodynamic analysis for position improvement. For precise CdA measurements, use wind tunnel testing or power-based field testing methods.
