# Suspicious Loitering and Abnormal Behavior Detection System

An intelligent video surveillance system based on YOLO and object tracking techniques for detecting suspicious loitering and abnormal human behaviors in video footage.

## Project Structure

```text
loitering_abnormal_behaviour_detection/
│
├── assets/          # Test videos
├── configs/         # Configuration files and detection zones
├── docs/            # Project documentation
├── outputs/         # Detection results and output videos
├── scripts/         # Main detection programs
├── tools/           # Utility and evaluation tools
├── weights/         # Model weights
├── requirements.txt
└── yolov8n.pt
```

### Main Directories

- **assets:** Contains test videos used to evaluate the system, including loitering, running, falling, and restricted-area intrusion scenarios.
- **outputs:** Stores the generated videos and results produced by the detection programs.
- **scripts:** Contains the main Python programs for detecting suspicious loitering and other abnormal behaviors.
- **tools:** Includes auxiliary tools for zone selection, video analysis, model evaluation, and performance testing.
- **configs:** Stores configuration files, including polygonal detection zones.
- **weights:** Contains the trained and pretrained model weights.

## Installation

Clone the repository:

```bash
git clone https://github.com/iman-moghaddam-1377/loitering_abnormal_behaviour_detection.git

cd loitering_abnormal_behaviour_detection
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

All commands should be executed from the project's root directory.

### 1. Suspicious Loitering Detection

Run the following command to start the loitering detection program:

```bash
python scripts/loitering_detection.py --source assets/loitering.mp4 
```

The program detects and tracks individuals and analyzes their movements to identify suspicious loitering behavior. The processed video and detection results are saved in the `outputs/` directory.

**Optional: Selecting a Detection Zone**

If you want to define or change the detection zone, run the following command:

```bash
python tools/zone_selector.py --source assets/loitering.mp4 --output configs/loitering_zone.json
```

Select the desired polygonal region in the video and press `s` to save the selected zone. The generated configuration file will be used when running the loitering detection program.

Then run the loitering detection program:

```bash
python scripts/loitering_detection.py --source assets/loitering.mp4 --zone configs/loitering_zone.json
```
Output demo:

![Loitering Detection](outputs/Demo/loitering_result_Abuse018_x264.gif)

### 2. Running Detection

```bash
python scripts/running_detection.py --source assets/running.mp4
```
Output demo:

![Running Detection](outputs/Demo/running_result.gif)


### 3. Fall Detection

```bash
python scripts/fall_detection.py --source assets/fall.mp4
```
Output demo:

![Fall Detection](outputs/Demo/fall_result_fall.gif)

### 4. Restricted-Area Intrusion Detection

Run the following command to start the restricted-area intrusion detection program:

```bash
python scripts/intrusion_detection.py --source assets/intrusion.mp4
```

The program detects and tracks individuals and identifies instances where a person enters a predefined restricted area. The processed video and detection results are saved in the `outputs/` directory.

**Optional: Selecting a Restricted Area**

If you want to define or change the restricted area, use the following command:

```bash
python tools/zone_selector.py --source assets/intrusion.mp4 --output configs/intrusion_zone.json
```

Select the desired polygonal region in the video and press `s` to save it. Then, run the intrusion detection program using the saved configuration file:

```bash
python scripts/intrusion_detection.py --source assets/intrusion.mp4 --zone configs/intrusion_zone.json
```

Output demo:

![Intrusion Detection](outputs/Demo/intrusion_result.gif)

## Output

The generated detection results, including processed videos and other program outputs, are stored in the `outputs/` directory.

## Technologies

- Python
- YOLO
- OpenCV
- Object Tracking
- Computer Vision
- Deep Learning
