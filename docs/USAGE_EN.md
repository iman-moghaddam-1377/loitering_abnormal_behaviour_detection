# Abnormal Behavior Detection Scripts - Usage Guide

Three independent scripts sharing the YOLO + ByteTrack infrastructure. Run all scripts from the project root directory.

---

## Environment Setup

```bash
pip install -r requirements.txt
```

Model weight files must be placed manually in the `weights/` directory. See README.md for details.

---

## 1. Fall Detection — `scripts/fall_detection.py`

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

## 2. Running Detection — `scripts/running_detection.py`

Uses YOLO detection + ByteTrack tracking + pixel-speed calculation. Label format: `ID:X running 0.XX`.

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

## 3. Restricted-Zone Intrusion Detection — `scripts/intrusion_detection.py`

Detects pedestrians entering predefined restricted areas. **The area must first be configured using the zone selection tool** (two-step process).

### Step 1: Configure the Restricted Zone

```bash
python tools/zone_selector.py --source <video_path> --output configs/forbidden_zone.json
```

| Action | Function |
|---|---|
| Left mouse click | Add a vertex to the current region |
| Right mouse click | Undo the previous vertex |
| `n` | Create a new region |
| `Tab` / `]` / `[` | Switch the region being edited |
| `d` | Delete the current region |
| `c` | Clear the vertices of the current region |
| `s` | Save all regions to JSON |
| `q` | Quit without saving |
| `1`-`9` | Jump to the 10%-90% position in the video |

### Step 2: Run Detection

```bash
python scripts/intrusion_detection.py --source <video_path> --zone configs/forbidden_zone.json --output outputs/intrusion_demo.mp4
```

| Parameter | Default Value | Description |
|---|---|---|
| `--source` | None (required) | Input video path, or `0` to use a camera |
| `--output` | `outputs/intrusion_demo.mp4` | Output video path |
| `--zone` | None (uses the example zone) | Restricted-zone JSON configuration path |

Output: Video + JSON event log in the terminal

---

## 4. Quick Start (Using the Test Videos Included in the Repository)

After cloning the repository, you can run the complete workflow directly using the test videos in the `assets/` directory:

### 4.1 Fall Detection

```bash
# Use the included test video
python scripts/fall_detection.py --source assets/fall.mp4 --output outputs/fall_result.mp4 --extract-keyframes --keyframe-dir outputs/fall_keyframes

# Disable keyframe extraction (detection only; faster)
python scripts/fall_detection.py --source assets/fall.mp4 --no-extract-keyframes
```

### 4.2 Running Detection

```bash
# Use the included test video
python scripts/running_detection.py --source assets/running.mp4 --output outputs/running_result.mp4 --conf-trigger 0.50 --log outputs/running_events.json

# Switch to a lightweight model for faster processing
python scripts/running_detection.py --source assets/running.mp4 --model yolov8n.pt --conf-trigger 0.35
```

### 4.3 Restricted-Zone Intrusion Detection

```bash
# Step 1: Configure the zone (only needs to be done once)
python tools/zone_selector.py --source assets/intrusion.mp4 --output configs/forbidden_zone.json

# Step 2: Run detection
python scripts/intrusion_detection.py --source assets/intrusion.mp4 --zone configs/forbidden_zone.json --output outputs/intrusion_result.mp4

# Skip JSON configuration and run detection with the example zone
python scripts/intrusion_detection.py --source assets/intrusion.mp4
```

### Using Your Own Video

Replace `assets/xxx.mp4` in the commands above with the path to your video:

```bash
python scripts/fall_detection.py --source your_video.mp4 --output outputs/fall_result.mp4
```

---

## 5. Utility Scripts

| Tool | Purpose |
|---|---|
| `tools/zone_selector.py` | Interactive restricted-zone configuration |
| `tools/export_alerts.py` | Export all alerts to JSON for evaluation |
| `tools/frame_viewer.py` | View a video frame by frame |
| `tools/measure_fps.py` | Measure detection FPS |
| `tools/measure_pipeline.py` | Measure the latency of each pipeline stage |
| `tools/measure_tracking.py` | Measure tracking metrics |
| `tools/run_eval.py` | Evaluate the model (dataset required) |
| `tools/check_env.py` | Check the environment |

---

## 6. Directory Conventions

- Input videos are prepared by the user and passed through `--source`.
- By default, output files are written to the `outputs/` directory.
- Model weights should be placed in the `weights/` directory (not tracked by Git).
- Zone configuration files are stored in the `configs/` directory.
