#Loitering - Abnormal Behavior Detection Scripts - Usage Guide

Four independent scripts for detecting suspicious loitering and abnormal human behaviors, sharing the project's YOLO-based detection and tracking infrastructure. Run all commands from the project root directory.

---

## Environment Setup

```bash
pip install -r requirements.txt
```

---

## 1. Suspicious Loitering Detection — `scripts/loitering_detection.py`

Run the following command to start the loitering detection program:

```bash
python scripts/loitering_detection.py --source assets/loitering.mp4
```

The program detects and tracks individuals and analyzes their movements to identify suspicious loitering behavior. The processed video and detection results are saved in the `outputs/` directory.

| Parameter | Default Value | Description |
|---|---|---|
| `--source` | None (required) | Input video path, webcam index (e.g. `0`), or RTSP URL |
| `--output` | `outputs/loitering_result.mp4` | Path for the annotated output video |
| `--model` | `yolov8n.pt` | YOLO model weights |
| `--tracker` | `bytetrack.yaml` | Tracker configuration file |
| `--device` | Automatic | Inference device, such as `cpu` or `0` for GPU |
| `--conf` | `0.35` | YOLO person-detection confidence threshold |
| `--imgsz` | `640` | Inference image size |
| `--trail-length` | `100` | Maximum number of recent trajectory points drawn for each person |
| `--no-trails` | Disabled | Disable drawing movement trajectories |
| `--zone` | None (whole frame) | JSON file containing the polygonal monitoring zone |
| `--zone-points` | None | Polygon coordinates in the format `x1,y1;x2,y2;x3,y3` |
| `--min-dwell` | `20.0` seconds | Minimum continuous time a person must remain in the monitoring area |
| `--window` | `20.0` seconds | Time window used for trajectory analysis |
| `--max-speed` | `0.060` | Maximum normalized mean speed for a loitering candidate |
| `--max-radius` | `0.045` | Maximum normalized trajectory radius |
| `--min-path` | `0.025` | Minimum normalized accumulated movement required |
| `--max-efficiency` | `0.45` | Maximum net-displacement-to-path ratio for repetitive movement |
| `--forget-after` | `3.0` seconds | Time after which an unseen track is removed |
| `--alert-repeat` | `15.0` seconds | Minimum interval between repeated alerts for the same track |
| `--no-display` | Disabled | Disable the OpenCV display window |
| `--no-save` | Disabled | Do not save the annotated output video |
| `--events` | `outputs/loitering_events.json` | Path for the JSON event log |

Output: `outputs/loitering_result.mp4` and `outputs/loitering_events.json` by default.

### Optional: Selecting a Detection Zone

If you want to define or change the area in which loitering is analyzed, run the zone selection tool:

```bash
python tools/zone_selector.py --source assets/loitering.mp4 --output configs/loitering_zone.json
```

Select the desired polygonal region in the video and press `s` to save it. Then run the loitering detection command above using the saved configuration file.

```bash
python scripts/loitering_detection.py --source assets/intrusion.mp4 --zone configs/forbidden_zone.json 
```

The `--zone` parameter specifies the JSON file containing the restricted-area configuration. If it is omitted, the program uses its example zone.

---

## 2. Fall Detection — `scripts/fall_detection.py`

Detects human falls using pose estimation, ByteTrack tracking, and trajectory analysis.

```bash
python scripts/fall_detection.py --source <video_path> --output outputs/fall_demo.mp4
```

| Parameter | Default Value | Description |
|---|---|---|
| `--source` | None (required) | Input video path |
| `--output` | `outputs/fall_demo.mp4` | Output video path |
| `--extract-keyframes` / `--no-extract-keyframes` | Enabled | Whether to extract keyframes around falls |
| `--keyframe-dir` | `outputs/highlights` | Keyframe output directory |
| `--keyframe-range` | `10` | Keyframe extraction range: ±N frames |
| `--keyframe-step` | `2` | Keyframe extraction step size |

Output: `outputs/fall_demo.mp4`, `outputs/highlights/fall_*.png`

---

## 3. Running Detection — `scripts/running_detection.py`

Uses YOLO detection, ByteTrack tracking, and pixel-speed calculation. Label format: `ID:X running 0.XX`.

```bash
python scripts/running_detection.py --source <video_path> --output outputs/running_demo.mp4
```

| Parameter | Default Value | Description |
|---|---|---|
| `--source` | None (required) | Input video path |
| `--output` | `outputs/running_demo.mp4` | Output video path |
| `--log` | `outputs/running_events.json` | Event log JSON path |
| `--conf-trigger` | `0.50` | Display threshold (lower values show more detections) |
| `--model` | `weights/yolov8s.pt` | YOLO model path |
| `--tracker` | `configs/bytetrack.yaml` | ByteTrack configuration path |

Output: `outputs/running_demo.mp4`, `outputs/running_events.json`

---

## 4. Restricted-Area Intrusion Detection — `scripts/intrusion_detection.py`

Detects pedestrians entering predefined restricted areas.

Run the following command to start detection using the example zone configuration:

```bash
python scripts/intrusion_detection.py --source assets/intrusion.mp4
```

### Optional: Selecting a Restricted Area

If you want to define or change the restricted area, use the zone selection tool:

```bash
python tools/zone_selector.py --source assets/intrusion.mp4 --output configs/forbidden_zone.json
```

Select the desired polygonal region in the video and press `s` to save it. Then run intrusion detection using the saved configuration:

```bash
python scripts/intrusion_detection.py --source assets/intrusion.mp4 --zone configs/forbidden_zone.json --output outputs/intrusion_demo.mp4
```

The `--zone` parameter specifies the JSON file containing the restricted-area configuration. If it is omitted, the program uses its example zone.

| Parameter | Default Value | Description |
|---|---|---|
| `--source` | None (required) | Input video path, or `0` to use a camera |
| `--output` | `outputs/intrusion_demo.mp4` | Output video path |
| `--zone` | None (uses the example zone) | Restricted-zone JSON configuration path |

Output: Processed video and JSON event information printed in the terminal.

---

## 5. Quick Start (Using the Test Videos Included in the Repository)

After installing the dependencies, you can run the programs using the test videos in the `assets/` directory.

### 5.1 Suspicious Loitering Detection

```bash
# Run loitering detection
python scripts/loitering_detection.py --source assets/loitering.mp4 --zone configs/loitering_zone.json

# Optional: Create or update the loitering detection zone
python tools/zone_selector.py --source assets/loitering.mp4 --output configs/loitering_zone.json
```

### 5.2 Fall Detection

```bash
# Run fall detection and extract keyframes
python scripts/fall_detection.py --source assets/fall.mp4 --output outputs/fall_result.mp4 --extract-keyframes --keyframe-dir outputs/fall_keyframes

# Disable keyframe extraction (detection only; faster)
python scripts/fall_detection.py --source assets/fall.mp4 --no-extract-keyframes
```

### 5.3 Running Detection

```bash
# Run running detection
python scripts/running_detection.py --source assets/running.mp4 --output outputs/running_result.mp4 --conf-trigger 0.50 --log outputs/running_events.json

# Switch to a lightweight model for faster processing
python scripts/running_detection.py --source assets/running.mp4 --model yolov8n.pt --conf-trigger 0.35
```

### 5.4 Restricted-Area Intrusion Detection

```bash
# Run using the example zone
python scripts/intrusion_detection.py --source assets/intrusion.mp4

# Optional: Configure a restricted area and run detection with it
python tools/zone_selector.py --source assets/intrusion.mp4 --output configs/forbidden_zone.json
python scripts/intrusion_detection.py --source assets/intrusion.mp4 --zone configs/forbidden_zone.json --output outputs/intrusion_result.mp4
```

### Using Your Own Video

Replace the example video paths in the commands above with the path to your own video:

```bash
python scripts/fall_detection.py --source your_video.mp4 --output outputs/fall_result.mp4
```

---

## 6. Utility Scripts

| Tool | Purpose |
|---|---|
| `tools/zone_selector.py` | Interactive polygonal-zone configuration for loitering and intrusion detection |
| `tools/export_alerts.py` | Export alerts to JSON for evaluation |
| `tools/frame_viewer.py` | View a video frame by frame |
| `tools/measure_fps.py` | Measure detection FPS |
| `tools/measure_pipeline.py` | Measure the latency of each pipeline stage |
| `tools/measure_tracking.py` | Measure tracking metrics |
| `tools/run_eval.py` | Evaluate the model (dataset required) |
| `tools/check_env.py` | Check the environment |

---

## 7. Directory Conventions

- Test videos are stored in the `assets/` directory and passed to the scripts through `--source`.
- Generated videos and other program outputs are stored in the `outputs/` directory.
- Model weights should be placed in the `weights/` directory (not tracked by Git).
- Zone configuration files are stored in the `configs/` directory.
- The main detection programs are located in the `scripts/` directory.
