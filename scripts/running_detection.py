import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict, deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    from _common import (
        PROJECT_ROOT,
        open_video,
        get_video_props,
        create_video_writer,
        resolve_tracker,
        show_frame,
        extract_event_keyframes,
        cleanup_resources,
    )
except ImportError:
    # Fallback when _common is not on sys.path (e.g. running script directly)
    _root = Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from _common import (
        PROJECT_ROOT,
        open_video,
        get_video_props,
        create_video_writer,
        resolve_tracker,
        show_frame,
        extract_event_keyframes,
        cleanup_resources,
    )

# ============================================================
# Configuration parameters
# ============================================================
DEFAULT_SOURCE = None  # The input video must be specified via --source
DEFAULT_OUTPUT = str(PROJECT_ROOT / "outputs" / "running_demo.mp4")
DEFAULT_LOG = str(PROJECT_ROOT / "outputs" / "running_events.json")
DEFAULT_MODEL = "weights/yolov8s.pt"

# ---- Detection thresholds (Fix 1: region-based dual thresholds)----
DET_CONF_MAIN = 0.55                       # Strict threshold for the central region (prevents false detections of pillars)
DET_CONF_EDGE = 0.35                       # Lenient threshold for edge regions (recovers partially visible people)
EDGE_MARGIN = 80                           # Pixel margin for edge detection
IOU_THRESHOLD = 0.5
PERSON_CLASS = 0                           # COCO person

# ---- ByteTrack (Fix 3: tuned parameters are provided by configs/bytetrack.yaml)----
TRACKER_CONFIG = str(PROJECT_ROOT / "configs" / "bytetrack.yaml")

# ---- Trajectory & confidence parameters ----
TRAJ_MAXLEN = 60                           # Maximum trajectory points to retain (increased to support evidence inheritance)
RUN_CONF_WINDOW = 10                       # Temporal window (frames): too short is unstable; too long causes delay

# ---- Confidence normalization parameters ----
SPEED_THRESH_NORM = 80.0                   # Pixels/second; reaching this speed gives speed_score 1.0
DISPL_THRESH_NORM = 150.0                  # Pixels; reaching this cumulative window displacement gives displ_score 1.0
RUN_CONF_TRIGGER = 0.50                    # Display threshold (<0.5 does not display running; 0.4 detects more / 0.6 detects less)

# ---- Alert log cooldown ----
ALERT_COOLDOWN_FRAMES = 30                 # Minimum interval between two log entries for the same ID

# ---- New ID buffer period (Fix 2)----
ID_DISPLAY_MIN_FRAMES = 5                  # Render only after the ID has survived for at least N frames

# ---- ID-switch inheritance (Fix 4)----
SWITCH_DIST_THRESH = 80                    # Pixel distance threshold
SWITCH_TIME_THRESH = 30                    # Frame threshold

# ---- Trajectory cleanup (Fix 5)----
TRAJ_TIMEOUT_FRAMES = 15                   # Number of frames to retain a trajectory after an ID disappears

# ---- Trajectory drawing ----
TRAJ_LINE_NORMAL_COLOR = (180, 180, 180)   # Normal person: thin gray line
TRAJ_LINE_RUNNING_COLOR = (0, 0, 255)      # Runner: thick red line
TRAJ_LINE_NORMAL_THICK = 1
TRAJ_LINE_RUNNING_THICK = 3

# ---- Drawing ----
BOX_COLOR = (0, 0, 255)                    # BGR Red
BOX_THICKNESS = 3
LABEL_PREFIX = "running"
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.8
FONT_THICKNESS = 2
TEXT_COLOR = (255, 255, 255)               # White text

# ---- Automatic keyframe extraction ----
KEYFRAME_EXTRACT_ENABLED = True
KEYFRAME_RANGE = 10
KEYFRAME_STEP = 2
KEYFRAME_OUTPUT_DIR = "outputs/highlights"

# ============================================================
# Global state
# ============================================================
traj_history = defaultdict(lambda: deque(maxlen=TRAJ_MAXLEN))  # track_id → [(cx,cy,frame_idx), ...]
events_log = []                             # Alert event list
run_cooldown = {}                           # {tid: Frame index of the previous alert log entry}(prevents duplicate logging)

# Fix 2: New ID buffer
id_birth_frame = {}                         # {track_id: first appeared at frame_idx}
id_alive_frames = defaultdict(int)          # {track_id: number of frames alive}

# Fix 4: ID-switch evidence inheritance
last_centers = {}                           # {tid: (cx, cy, frame_idx)}

# Current-frame confidence cache
current_confidences = {}                    # {tid: running_confidence}


# ============================================================
# Fix 1: Region-based detection filtering
# ============================================================
def filter_detections(xyxy, confs, frame_w, frame_h):
    """Two-stage threshold filtering: strict in the central region (DET_CONF_MAIN), lenient in edge regions (DET_CONF_EDGE).
    Return the list of retained indices."""
    keep = []
    for i in range(len(confs)):
        x1, y1, x2, y2 = xyxy[i]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        is_edge = (cx < EDGE_MARGIN or cx > frame_w - EDGE_MARGIN or
                   cy < EDGE_MARGIN or cy > frame_h - EDGE_MARGIN)
        threshold = DET_CONF_EDGE if is_edge else DET_CONF_MAIN
        if confs[i] >= threshold:
            keep.append(i)
    return keep


# ============================================================
# Fix 2: New ID rendering check
# ============================================================
def should_render(tid):
    """Allow rendering only when the ID has been alive for at least ID_DISPLAY_MIN_FRAMES frames."""
    return id_alive_frames.get(tid, 0) >= ID_DISPLAY_MIN_FRAMES


# ============================================================
# Fix 4: ID-switch evidence inheritance
# ============================================================
def inherit_evidence_on_id_switch(new_tid, new_center, frame_idx, current_ids):
    """When a new ID first appears, find a recently disappeared old ID nearby and inherit its trajectory history.
    Confidence is naturally inherited through the trajectory; no separate handling is required."""
    for old_tid, (ox, oy, of) in list(last_centers.items()):
        if old_tid in current_ids:
            continue
        if frame_idx - of > SWITCH_TIME_THRESH:
            continue
        dist = np.sqrt((new_center[0] - ox) ** 2 + (new_center[1] - oy) ** 2)
        if dist < SWITCH_DIST_THRESH:
            # Inherit trajectory history (confidence is naturally inherited through traj_history)
            if old_tid in traj_history:
                traj_history[new_tid] = deque(traj_history[old_tid], maxlen=TRAJ_MAXLEN)
            # Inherit the number of frames alive (so the new ID can be rendered immediately)
            if old_tid in id_alive_frames:
                id_alive_frames[new_tid] = id_alive_frames[old_tid]
            # Inherit cooldown state
            if old_tid in run_cooldown:
                run_cooldown[new_tid] = run_cooldown[old_tid]
            # Clean up old ID
            del last_centers[old_tid]
            traj_history.pop(old_tid, None)
            id_alive_frames.pop(old_tid, None)
            run_cooldown.pop(old_tid, None)
            id_birth_frame.pop(old_tid, None)
            current_confidences.pop(old_tid, None)
            print(f"  [ID switch] {old_tid} -> {new_tid}  Distance:{dist:.0f}px  evidence inherited")
            return True
    return False


# ============================================================
# Fix 5: Trajectory cleanup
# ============================================================
def cleanup_dead_tracks(current_ids, frame_idx):
    """Clear all state for IDs that have not appeared for more than TRAJ_TIMEOUT_FRAMES frames."""
    dead_ids = []
    for tid in list(traj_history.keys()):
        if tid not in current_ids:
            last_seen = last_centers.get(tid, (0, 0, frame_idx))[2]
            if frame_idx - last_seen > TRAJ_TIMEOUT_FRAMES:
                dead_ids.append(tid)

    for tid in dead_ids:
        traj_history.pop(tid, None)
        last_centers.pop(tid, None)
        id_alive_frames.pop(tid, None)
        id_birth_frame.pop(tid, None)
        run_cooldown.pop(tid, None)
        current_confidences.pop(tid, None)

    return len(dead_ids)


# ============================================================
# Continuous confidence calculation (replaces the previous binary speed classification)
# ============================================================
def compute_running_confidence(track_id, fps=30):
    """
    Input: track_id; read the (cx, cy, frame_idx) trajectory from traj_history
    Output: continuous confidence from 0.00 to 1.00
    Evidence 1 (weight 0.5): average speed
    Evidence 2 (weight 0.3): cumulative displacement
    Evidence 3 (weight 0.2): directional stability
    """
    traj = list(traj_history[track_id])
    if len(traj) < RUN_CONF_WINDOW:
        return 0.0

    recent = traj[-RUN_CONF_WINDOW:]

    # Evidence 1: average speed
    speeds = []
    for i in range(1, len(recent)):
        x1, y1, f1 = recent[i - 1][0], recent[i - 1][1], recent[i - 1][2]
        x2, y2, f2 = recent[i][0], recent[i][1], recent[i][2]
        dt = max((f2 - f1) / fps, 1e-6)
        dist = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        speeds.append(dist / dt)
    avg_speed = np.mean(speeds) if speeds else 0.0
    speed_score = min(1.0, avg_speed / SPEED_THRESH_NORM)

    # Evidence 2: cumulative displacement
    total_displ = sum(s * (1.0 / fps) for s in speeds)
    displ_score = min(1.0, total_displ / DISPL_THRESH_NORM)

    # Evidence 3: directional stability
    angles = []
    for i in range(1, len(recent)):
        dx = recent[i][0] - recent[i - 1][0]
        dy = recent[i][1] - recent[i - 1][1]
        if dx * dx + dy * dy > 4:  # Only displacements > 2px are counted
            angles.append(np.arctan2(dy, dx))
    if len(angles) >= 3:
        sin_mean = np.mean(np.sin(angles))
        cos_mean = np.mean(np.cos(angles))
        direc_score = (sin_mean ** 2 + cos_mean ** 2) ** 0.5
    else:
        direc_score = 0.0

    # Weighted fusion
    conf = 0.5 * speed_score + 0.3 * displ_score + 0.2 * direc_score
    return round(min(1.0, conf), 2)


# ============================================================
# Trajectory drawing (Fix 5: dual filtering)
# ============================================================
def draw_trajectory_lines(frame, current_ids):
    """Draw the motion trajectories of all people. Runners use thick red lines; normal people use thin gray lines.
    Draw only currently active IDs that pass should_render."""
    for tid, traj in traj_history.items():
        if tid not in current_ids:
            continue
        if not should_render(tid):
            continue
        if len(traj) < 2:
            continue
        points = [(int(t[0]), int(t[1])) for t in traj]
        is_running = current_confidences.get(tid, 0.0) >= RUN_CONF_TRIGGER
        color = TRAJ_LINE_RUNNING_COLOR if is_running else TRAJ_LINE_NORMAL_COLOR
        thick = TRAJ_LINE_RUNNING_THICK if is_running else TRAJ_LINE_NORMAL_THICK
        cv2.circle(frame, points[-1], radius=4, color=color, thickness=-1)
        for i in range(1, len(points)):
            cv2.line(frame, points[i - 1], points[i], color, thickness=thick, lineType=cv2.LINE_AA)


# ============================================================
# Draw running bounding boxes (enhanced version: color gradient + ID:X running 0.XX label)
# ============================================================
def draw_running_box(frame, tid, bbox, confidence):
    """Runner: color gradient (orange 0.5-0.7 → red 0.7+), label 'ID:X running 0.XX'"""
    if not should_render(tid):
        return
    x1, y1, x2, y2 = map(int, bbox)

    # Color gradient (BGR): orange (0,128,255) → red (0,0,255)
    if confidence < RUN_CONF_TRIGGER:
        return
    elif confidence < 0.7:
        color = (0, 128, 255)   # Orange
    else:
        color = (0, 0, 255)     # Red

    thickness = 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    label = f"ID:{tid} running {confidence:.2f}"
    font_scale = 0.55
    font_thick = 2
    (tw, th), baseline = cv2.getTextSize(label, FONT, font_scale, font_thick)
    cv2.rectangle(frame, (x1, y1 - th - baseline - 6), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - baseline - 4),
                FONT, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)


# ============================================================
# Normal pedestrian box (cyan; retain ID tracking visualization)
# ============================================================
def draw_normal_box(frame, tid, bbox):
    """Normal pedestrian: cyan box + 'ID:X' label"""
    if not should_render(tid):
        return
    x1, y1, x2, y2 = map(int, bbox)
    color = (255, 255, 0)  # Cyan BGR
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    label = f"ID:{tid}"
    font_scale = 0.45
    font_thick = 1
    (tw, th), baseline = cv2.getTextSize(label, FONT, font_scale, font_thick)
    cv2.rectangle(frame, (x1, y1 - th - baseline - 4), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - baseline - 2),
                FONT, font_scale, (0, 0, 0), font_thick, cv2.LINE_AA)


# Keyframe extraction is implemented by extract_event_keyframes (imported from _common)


# ============================================================
# Main process
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Running detection script — YOLO + ByteTrack + speed calculation")
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE,
                        help="Input video path (required)")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT),
                        help=f"Output video path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--log", type=str, default=str(DEFAULT_LOG),
                        help=f"JSON event log path (default: {DEFAULT_LOG})")
    parser.add_argument("--conf-trigger", type=float, default=RUN_CONF_TRIGGER,
                        help=f"Running display/alert threshold (default: {RUN_CONF_TRIGGER}; lower → more detections, higher → fewer detections)")
    parser.add_argument("--speed-norm", type=float, default=SPEED_THRESH_NORM,
                        help=f"Speed normalization reference value in px/s (default: {SPEED_THRESH_NORM})")
    parser.add_argument("--displ-norm", type=float, default=DISPL_THRESH_NORM,
                        help=f"Displacement normalization reference value in px (default: {DISPL_THRESH_NORM})")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"YOLO model (default: {DEFAULT_MODEL})")
    parser.add_argument("--tracker", type=str, default=TRACKER_CONFIG,
                        help=f"ByteTrack configuration path (default: {TRACKER_CONFIG})")
    parser.add_argument("--extract-keyframes", action="store_true", default=KEYFRAME_EXTRACT_ENABLED,
                        help="Automatically extract keyframes after running is detected (enabled by default)")
    parser.add_argument("--no-extract-keyframes", action="store_true",
                        help="Disable automatic keyframe extraction")
    parser.add_argument("--keyframe-dir", type=str, default=KEYFRAME_OUTPUT_DIR,
                        help=f"Keyframe output directory (default: {KEYFRAME_OUTPUT_DIR})")
    args = parser.parse_args()

    if args.source is None:
        print("[X] Error: the input video path must be specified via --source")
        print("    Usage: python scripts/running_detection.py --source <video_path>")
        sys.exit(1)

    VIDEO_INPUT = Path(args.source)
    VIDEO_OUTPUT = Path(args.output)
    VIDEO_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH = Path(args.log)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not VIDEO_INPUT.exists():
        print(f"[X] Input video not found: {VIDEO_INPUT}")
        sys.exit(1)

    # Fix 3: Check whether the tracker configuration file exists; fall back to the built-in configuration
    tracker_yaml = resolve_tracker(args.tracker)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = (device == "cuda")
    print(f"[i] Inference device: {device.upper()}" + (" (FP16)" if half else ""))
    print(f"[i] Detection thresholds: center{DET_CONF_MAIN} / edge{DET_CONF_EDGE} (margin{EDGE_MARGIN}px)")
    print(f"[i] New ID display threshold: {ID_DISPLAY_MIN_FRAMES} frames  |  ID-switch inheritance: {SWITCH_DIST_THRESH}px/{SWITCH_TIME_THRESH}frames")
    print(f"[i] Running confidence: trigger >{args.conf_trigger}  |  speed normalization{args.speed_norm}px/s  |  displacement normalization{args.displ_norm}px")
    print(f"[i] Trajectory timeout cleanup: {TRAJ_TIMEOUT_FRAMES} frames  |  Alert cooldown: {ALERT_COOLDOWN_FRAMES} frames")

    print(f"[i] Loading detection model: {args.model}")
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"[X] Failed to load model: {e}")
        sys.exit(1)

    cap = open_video(str(VIDEO_INPUT))
    props = get_video_props(cap)
    fps, frame_w, frame_h, total_frames = (props["fps"], props["width"],
                                            props["height"], props["total_frames"])
    print(f"[i] Video information: {frame_w}x{frame_h}, {fps:.1f} FPS, {total_frames} frames")

    out = create_video_writer(str(VIDEO_OUTPUT), fps, (frame_w, frame_h))

    frame_idx = 0
    alert_frames = []
    conf_trigger = args.conf_trigger

    print("\n[>] Starting frame-by-frame inference (detection + tracking + confidence calculation)...")
    print("    (Press Q to stop early)\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Fix 1: model.track() use a lenient threshold; filter_detections performs region-based filtering afterward
        results = model.track(
            frame, conf=DET_CONF_EDGE, iou=IOU_THRESHOLD,
            device=device, half=half, tracker=tracker_yaml,
            persist=True, verbose=False, classes=[PERSON_CLASS],
        )

        active_ids = set()

        for result in results:
            if result.boxes is None:
                continue

            boxes_data = result.boxes.data
            if boxes_data is None or len(boxes_data) == 0:
                continue

            # Extract track IDs
            if result.boxes.id is not None:
                try:
                    ids_arr = result.boxes.id.cpu().numpy().astype(int)
                except Exception:
                    ids_arr = np.asarray(result.boxes.id).astype(int)
            else:
                ids_arr = list(range(len(boxes_data)))

            xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            # Fix 1: Region-based detection filtering
            keep_indices = filter_detections(xyxy, confs, frame_w, frame_h)

            for i in keep_indices:
                tid = int(ids_arr[i])
                active_ids.add(tid)

                x1, y1, x2, y2 = xyxy[i]
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                bbox = (x1, y1, x2, y2)

                # Fix 2: Update ID lifetime state
                if tid not in id_birth_frame:
                    id_birth_frame[tid] = frame_idx
                    # Fix 4: Try to inherit evidence when a new ID first appears
                    inherit_evidence_on_id_switch(tid, (cx, cy), frame_idx, active_ids)
                id_alive_frames[tid] += 1

                # Fix 4: Update most recent position
                last_centers[tid] = (cx, cy, frame_idx)

                # Record trajectory (cx, cy, frame_idx)
                traj_history[tid].append((cx, cy, frame_idx))

                # ---- Calculate running confidence ----
                if should_render(tid):
                    run_conf = compute_running_confidence(tid, fps=fps)
                    current_confidences[tid] = run_conf

                    if run_conf >= conf_trigger:
                        # Runner: red/orange box + label
                        draw_running_box(frame, tid, bbox, run_conf)

                        # Alert log (cooldown prevents duplicates)
                        last_log = run_cooldown.get(tid, -ALERT_COOLDOWN_FRAMES)
                        if frame_idx - last_log >= ALERT_COOLDOWN_FRAMES:
                            alert_frames.append(frame_idx)
                            events_log.append({
                                "frame_id": frame_idx,
                                "track_id": tid,
                                "confidence": run_conf,
                                "bbox": [round(float(x1), 1), round(float(y1), 1),
                                         round(float(x2), 1), round(float(y2), 1)],
                            })
                            run_cooldown[tid] = frame_idx
                            print(f"  [ALERT] Frame #{frame_idx}  ID:{tid}  running {run_conf:.2f}")
                    else:
                        # Normal pedestrian: cyan box
                        draw_normal_box(frame, tid, bbox)

        # Fix 5: Trajectory cleanup
        cleanup_dead_tracks(active_ids, frame_idx)

        # Fix 5: Draw everyone's trajectory lines
        draw_trajectory_lines(frame, active_ids)

        out.write(frame)
        frame_idx += 1

        # ---- Progress & statistics ----
        if frame_idx % max(1, int(fps)) == 0 or frame_idx == total_frames:
            pct = frame_idx / total_frames * 100 if total_frames else 0
            # Calculate confidence distribution
            confs_list = [v for k, v in current_confidences.items()
                          if k in active_ids and should_render(k)]
            print(f"    Progress: {frame_idx}/{total_frames} ({pct:.1f}%)  "
                  f"| Alerts: {len(events_log)}  "
                  f"| conf>={conf_trigger}:{len([c for c in confs_list if c >= conf_trigger])}/{len(confs_list)}", end="\r")

        if frame_idx % (max(1, int(fps)) * 5) == 0:
            # Print detailed statistics every 5 seconds
            confs_list = [v for k, v in current_confidences.items()
                          if k in active_ids and should_render(k)]
            high = sum(1 for c in confs_list if c >= 0.7)
            mid = sum(1 for c in confs_list if 0.5 <= c < 0.7)
            low = sum(1 for c in confs_list if c < 0.5)
            print(f"\n  [STATS] frame={frame_idx} active={len(active_ids)}, "
                  f"confidence distribution: >=0.7:{high}  0.5-0.7:{mid}  <0.5:{low}")

        if not show_frame(frame, "Running Detection (press Q to quit)", "q"):
            print("\n[!] Stopped early by user.")
            break

    cleanup_resources(cap, out)

    # ---- Save JSON event log ----
    class _NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            return super().default(obj)

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(events_log, f, indent=2, ensure_ascii=False, cls=_NumpyEncoder)

    # ---- Summary output ----
    print("\n\n[OK] Processing completed!")
    print(f"    Total frames: {frame_idx}")
    print(f"    Total alerts: {len(events_log)}")
    print(f"    Output video: {VIDEO_OUTPUT}")
    print(f"    Event log: {LOG_PATH}")
    if events_log:
        print(f"    Alert frame indices: {[e['frame_id'] for e in events_log]}")
        # Confidence summary
        all_confs = [e['confidence'] for e in events_log]
        print(f"    Alert confidence range: {min(all_confs):.2f} ~ {max(all_confs):.2f}  Mean: {sum(all_confs)/len(all_confs):.2f}")

        # ---- Automatic keyframe extraction ----
        do_extract = args.extract_keyframes and not args.no_extract_keyframes
        if do_extract:
            extract_event_keyframes(
                video_path=VIDEO_OUTPUT,
                event_frames=alert_frames,
                output_dir=args.keyframe_dir,
                range_frames=KEYFRAME_RANGE,
                step=KEYFRAME_STEP,
                label="running",
            )
    else:
        print("\n[!] No running events detected.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n[X] Uncaught exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
