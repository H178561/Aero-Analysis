# Live Aero Analyzer 🚴💨

Desktop-first Python tool for live aero position analysis and bike-fit feedback from webcam or video.

It uses MediaPipe pose detection to estimate rider posture, highlight drag-heavy areas, and surface practical fit hints such as back angle, reach tendency, stack tendency, and saddle-height indicators.

## What the project includes

- `aero_analyzer.py` — main desktop app with native OpenCV UI
- `aero_analyzer_ui.py` — optional web-based Gradio UI for uploaded videos
- `requirements.txt` — Python dependencies

## Features

- Live webcam analysis
- Video file analysis (`.mp4`, `.mov`, etc.)
- Aero score and relative CdA estimate
- Bike-type-specific fit logic:
	- normal road bike
	- road bike with tribars
	- TT / triathlon bike
- Visual drag markers in red
- Suggestions overlay for posture changes
- Interactive desktop controls:
	- pause / resume
	- previous / next frame while paused
	- seek via frame slider for videos
	- zoom metrics panel
	- show / hide help and metrics panel
- Optional web UI for upload-and-process workflow

## Requirements

- Python 3.12 recommended
- macOS / Linux / Windows
- Webcam access for live mode
- Good side-view camera angle for best results

## Recommended setup

### 1. Create a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the desktop version

### Live webcam mode

```bash
python aero_analyzer.py
```

### Analyze a video

```bash
python aero_analyzer.py -v path/to/video.mov
```

### Analyze a video and save the annotated output

```bash
python aero_analyzer.py -v path/to/video.mov -o output.mp4
```

### Example with bike type and slower playback

```bash
python aero_analyzer.py -v path/to/video.mov -b road_aero -f 15
```

### Example with faster processing

```bash
python aero_analyzer.py \
	-v path/to/video.mov \
	-b road_aero \
	-f 20 \
	--analyze-every 2 \
	--process-scale 0.7 \
	--model-complexity 0 \
	--start-percent 50
```

## Desktop CLI options

### Core options

- `-v`, `--video` — input video path instead of webcam
- `-o`, `--output` — save annotated output video
- `-b`, `--bike-type` — one of `road`, `road_aero`, `tt_tri`
- `-f`, `--fps` — playback speed in frames per second for video mode

### Video navigation options

- `--start-percent` — start at a percentage of the video, e.g. `50`
- `--start-frame` — start at a specific frame number

### Performance options

- `--analyze-every` — only run pose analysis every Nth frame
- `--process-scale` — downscale analysis input, e.g. `0.7`
- `--model-complexity` — `0`, `1`, or `2` (`0` is fastest)

## Desktop controls

When the native app window is open:

- `SPACE` — pause / resume
- `Left Arrow` — previous frame when paused
- `Right Arrow` — next frame when paused
- `Trackbar` — jump to any frame in video mode
- `+` / `-` — increase / decrease metrics panel size
- `H` — show / hide metrics panel
- `?` — show / hide help overlay
- `Q` or `ESC` — quit

## Run the web version

The repo also contains an optional Gradio interface for uploaded videos.

### Start the web UI

```bash
python aero_analyzer_ui.py
```

Then open:

```text
http://localhost:7860
```

### Web UI notes

- Best for upload-and-process workflows
- Good when you want a simple browser interface
- Desktop version remains the better option for live frame stepping and video scrubbing

## Camera permission on macOS

If webcam mode fails with a camera authorization error:

1. Open **System Settings**
2. Go to **Privacy & Security** → **Camera**
3. Enable camera access for your terminal app or VS Code
4. Restart the terminal / app and run again

## Bike-fit metrics shown

- Aero score
- Relative CdA estimate
- Back angle
- Knee angle
- Hip angle
- Elbow angle
- Reach tendency
- Stack tendency
- Fit warnings such as:
	- saddle too high / low
	- reach too long / short
	- bars too high / low
	- too upright / too aggressive

## Performance tips

If analysis feels slow:

- use `--model-complexity 0`
- use `--process-scale 0.6` or `0.7`
- use `--analyze-every 2` or `3`
- use shorter clips for comparison runs

Recommended fast preset:

```bash
python aero_analyzer.py -v path/to/video.mov --model-complexity 0 --process-scale 0.7 --analyze-every 2
```

## Troubleshooting

### No pose detected

- make sure the rider is fully visible
- use a clean side profile
- improve lighting
- avoid loose clothing if possible

### Video opens but feels slow

- reduce `--model-complexity`
- reduce `--process-scale`
- increase `--analyze-every`

### Frame stepping behaves oddly

- pause the video first with `SPACE`
- use the frame trackbar to jump to the desired region
- then use arrow keys for fine-grained stepping

## Notes and limitations

- This is a 2D camera-based estimate, not a full 3D fit system
- CdA is relative and should be used for comparisons, not absolute validation
- Best results come from consistent camera placement and repeatable posture
