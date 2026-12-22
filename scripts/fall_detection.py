import argparse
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
        extract_track_ids,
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
        extract_track_ids,
        show_frame,
        extract_event_keyframes,
        cleanup_resources,
    )

# ============================================================
# Configuration parameters
# ============================================================
DEFAULT_SOURCE = None  # The input video must be specified via --source
DEFAULT_OUTPUT = str(PROJECT_ROOT / "outputs" / "fall_demo.mp4")
MODEL_NAME = "weights/yolov8n-pose.pt"
TRACKER_CONFIG = PROJECT_ROOT / "configs" / "bytetrack_fall.yaml"

# ---- Inference ----
DET_CONF = 0.25
IOU_THRESHOLD = 0.5

# ---- Pose-based fall thresholds ----
FALL_ASPECT_RATIO_THRESH = 1.0
FALL_HEAD_HIP_RATIO_THRESH = 0.35

# ---- Temporal smoothing ----
FALL_CONFIRM_WINDOW = 5
FALL_CONFIRM_MIN_RATIO = 0.5
FALL_HANGOVER_FRAMES = 30

# ---- Trajectory-based fall thresholds (core addition) ----
TRAJ_HISTORY_LEN = 10
TRAJ_CENTER_DROP_RATIO = 0.15
TRAJ_AR_CHANGE_RATIO = 1.5
TRAJ_FALL_FRAMES = 5
LOST_PERSON_GROUND_ZONE = 0.82
LOST_PERSON_FRAMES = 12
LOST_PERSON_MAX_MOVE = 0.015
LOST_PERSON_MIN_TRAJ = 15

# ---- Drawing ----
SKELETON_COLOR = (0, 255, 128)
KPT_COLOR = (0, 255, 0)
FALL_BOX_COLOR = (0, 0, 255)
SUSPECT_BOX_COLOR = (0, 140, 255)
NORMAL_BOX_COLOR = (255, 255, 0)
FALL_TEXT = "WARNING FALL"
FALL_FONT_SCALE = 2.0
FALL_FONT_THICKNESS = 4
FALL_TEXT_COLOR = (0, 0, 255)
KPT_CONF_THRESHOLD = 0.5

# ---- Trajectory line drawing ----
TRAJ_LINE_MAX_POINTS = 60       # Maximum number of trajectory points to keep
TRAJ_LINE_NORMAL_COLOR = (180, 180, 180)  # Normal person: thin gray line
TRAJ_LINE_FALL_COLOR = (0, 0, 255)        # Fallen person: thick red line
TRAJ_LINE_NORMAL_THICK = 1
TRAJ_LINE_FALL_THICK = 3

# ---- Automatic keyframe extraction ----
KEYFRAME_EXTRACT_ENABLED = True
KEYFRAME_RANGE = 10
KEYFRAME_STEP = 2
KEYFRAME_OUTPUT_DIR = "outputs/highlights"

SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# ============================================================
# Global state
# ============================================================
fall_history = defaultdict(list)
last_fall_frame = {}
last_global_fall_frame = -999

traj_history = defaultdict(lambda: deque(maxlen=TRAJ_LINE_MAX_POINTS))
traj_fall_counter = defaultdict(int)
last_active_frame = {}
last_known_bbox = {}
lost_fall_triggered = set()
lost_fall_frame = {}


# ============================================================
# Pose geometry assessment
# ============================================================
def is_fall_by_pose(keypoints_xy, bbox_width, bbox_height):
    if keypoints_xy is None or len(keypoints_xy) < 17:
        return False, 0.0

    kp = {name: kpt for name, kpt in zip(COCO_KEYPOINT_NAMES, keypoints_xy)}
    nose = kp["nose"]
    left_shoulder = kp["left_shoulder"]
    right_shoulder = kp["right_shoulder"]
    left_hip = kp["left_hip"]
    right_hip = kp["right_hip"]
    left_ankle = kp["left_ankle"]
    right_ankle = kp["right_ankle"]

    fall_score = 0.0

    if bbox_height > 0:
        ar = bbox_width / bbox_height
        if ar > FALL_ASPECT_RATIO_THRESH:
            fall_score += 0.5
        elif ar > 0.8:
            fall_score += 0.2

    head_y = nose[1] if nose[1] > 0 else None
    hip_y = (left_hip[1] + right_hip[1]) / 2.0 if (left_hip[1] > 0 and right_hip[1] > 0) else None
    ankle_y = (left_ankle[1] + right_ankle[1]) / 2.0 if (left_ankle[1] > 0 and right_ankle[1] > 0) else None

    if head_y is not None and hip_y is not None and ankle_y is not None:
        body_height = abs(ankle_y - head_y) + 1e-5
        head_hip_dist = abs(head_y - hip_y)
        ratio = head_hip_dist / body_height
        if ratio < FALL_HEAD_HIP_RATIO_THRESH:
            fall_score += 0.4
        elif ratio < 0.5:
            fall_score += 0.15

    shoulder_mid = np.array([(left_shoulder[0] + right_shoulder[0]) / 2.0,
                              (left_shoulder[1] + right_shoulder[1]) / 2.0])
    hip_mid = np.array([(left_hip[0] + right_hip[0]) / 2.0,
                         (left_hip[1] + right_hip[1]) / 2.0])
    torso_vec = hip_mid - shoulder_mid
    torso_len = np.linalg.norm(torso_vec) + 1e-5
    torso_verticality = abs(torso_vec[1]) / torso_len
    if torso_verticality < 0.45:
        fall_score += 0.3
    elif torso_verticality < 0.6:
        fall_score += 0.1

    return fall_score >= 0.45, fall_score


# ============================================================
# Trajectory-based fall detection: sudden center-point drop + sharp aspect-ratio change
# ============================================================
def is_fall_by_trajectory(track_id, frame_idx, frame_h):
    traj = list(traj_history[track_id])
    if len(traj) < TRAJ_FALL_FRAMES:
        return False

    recent = traj[-TRAJ_FALL_FRAMES:]
    older = traj[:-TRAJ_FALL_FRAMES]
    if len(older) < 2:
        return False

    older_cy = np.mean([t[1] for t in older])
    recent_cy = np.mean([t[1] for t in recent])
    cy_drop = (recent_cy - older_cy) / frame_h

    older_ar = np.mean([t[2] / max(t[3], 1) for t in older])
    recent_ar = np.mean([t[2] / max(t[3], 1) for t in recent])
    ar_change = recent_ar / max(older_ar, 1e-5)

    is_traj_fall = (cy_drop > TRAJ_CENTER_DROP_RATIO) and (ar_change > TRAJ_AR_CHANGE_RATIO)

    if is_traj_fall:
        traj_fall_counter[track_id] += 1
    else:
        traj_fall_counter[track_id] = max(0, traj_fall_counter[track_id] - 1)

    return traj_fall_counter[track_id] >= 3


# ============================================================
# Lost-track compensation: lost tracking + last position near the ground + slight movement = suspected fall
# ============================================================
def check_lost_person_fall(track_id, frame_idx, frame_h):
    """
    Lost-track compensation: lost tracking + last position near the ground + slight movement + sufficient trajectory history = suspected fall.
    Check only if the track_id was recently active and has accumulated a sufficient trajectory history.
    """
    # Clear triggered markers after timeout
    if track_id in lost_fall_triggered:
        if track_id in lost_fall_frame:
            if frame_idx - lost_fall_frame[track_id] > FALL_HANGOVER_FRAMES + 10:
                lost_fall_triggered.discard(track_id)
                lost_fall_frame.pop(track_id, None)
        return True

    if track_id not in last_active_frame:
        return False

    lost_duration = frame_idx - last_active_frame[track_id]
    if lost_duration < LOST_PERSON_FRAMES:
        return False

    # Check only recently lost tracks (lost for no more than N*2 frames)
    if lost_duration > LOST_PERSON_FRAMES * 3:
        return False

    # A sufficient trajectory history is required
    if len(traj_history[track_id]) < LOST_PERSON_MIN_TRAJ:
        return False

    if track_id not in last_known_bbox:
        return False

    lx1, ly1, lx2, ly2 = last_known_bbox[track_id]
    last_cy = (ly1 + ly2) / 2.0

    if last_cy / frame_h < LOST_PERSON_GROUND_ZONE:
        return False

    traj = list(traj_history[track_id])
    if len(traj) >= 3:
        positions = np.array([(t[0], t[1]) for t in traj[-3:]])
        if len(positions) >= 2:
            max_move = np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1))
            if max_move / frame_h > LOST_PERSON_MAX_MOVE:
                return False

    lost_fall_triggered.add(track_id)
    lost_fall_frame[track_id] = frame_idx
    global last_global_fall_frame
    last_global_fall_frame = frame_idx
    return True


# ============================================================
# Temporal smoothing + global state
# ============================================================
def should_display_fall(track_id, frame_idx, is_fall_now):
    fall_history[track_id].append((frame_idx, is_fall_now))
    if len(fall_history[track_id]) > FALL_CONFIRM_WINDOW:
        fall_history[track_id].pop(0)

    recent = fall_history[track_id]
    if len(recent) >= max(2, FALL_CONFIRM_WINDOW // 2):
        fall_ratio = sum(1 for _, f in recent if f) / len(recent)
    else:
        fall_ratio = 0.0

    if fall_ratio >= FALL_CONFIRM_MIN_RATIO:
        last_fall_frame[track_id] = frame_idx
        global last_global_fall_frame
        last_global_fall_frame = frame_idx

    if track_id in last_fall_frame:
        if frame_idx - last_fall_frame[track_id] <= FALL_HANGOVER_FRAMES:
            return True
        else:
            del last_fall_frame[track_id]

    return False


# ============================================================
# Drawing
# ============================================================
def draw_skeleton(frame, keypoints_xy, confidence, is_falling, bbox,
                  track_id=None, is_suspect=False):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    kpt_draw_thresh = KPT_CONF_THRESHOLD * 0.5 if (is_falling or is_suspect) else KPT_CONF_THRESHOLD

    for idx_a, idx_b in SKELETON_EDGES:
        if (idx_a >= len(keypoints_xy) or idx_b >= len(keypoints_xy)
                or idx_a >= len(confidence) or idx_b >= len(confidence)):
            continue
        if confidence[idx_a] < kpt_draw_thresh or confidence[idx_b] < kpt_draw_thresh:
            continue
        pt_a = (int(keypoints_xy[idx_a][0]), int(keypoints_xy[idx_a][1]))
        pt_b = (int(keypoints_xy[idx_b][0]), int(keypoints_xy[idx_b][1]))
        if pt_a[0] <= 0 or pt_a[1] <= 0 or pt_b[0] <= 0 or pt_b[1] <= 0:
            continue
        cv2.line(frame, pt_a, pt_b, SKELETON_COLOR, thickness=2, lineType=cv2.LINE_AA)

    for i, (kpt, conf) in enumerate(zip(keypoints_xy, confidence)):
        if conf < kpt_draw_thresh:
            continue
        x, y = int(kpt[0]), int(kpt[1])
        if x <= 0 or y <= 0:
            continue
        cv2.circle(frame, (x, y), radius=4, color=KPT_COLOR, thickness=-1, lineType=cv2.LINE_AA)

    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
    if is_falling:
        box_color = FALL_BOX_COLOR
    elif is_suspect:
        box_color = SUSPECT_BOX_COLOR
    else:
        box_color = NORMAL_BOX_COLOR
    cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), box_color, thickness=2)

    id_label = f"ID:{track_id}" if track_id is not None else ""
    if id_label:
        (tw, th), _ = cv2.getTextSize(id_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (ix1, iy1 - th - 6), (ix1 + tw + 4, iy1), box_color, -1)
        cv2.putText(frame, id_label, (ix1 + 2, iy1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_fall_banner(frame, is_suspect=False):
    h, w = frame.shape[:2]
    txt = "WARNING FALL?" if is_suspect else FALL_TEXT
    color = SUSPECT_BOX_COLOR if is_suspect else FALL_TEXT_COLOR
    text_size = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX,
                                FALL_FONT_SCALE, FALL_FONT_THICKNESS)[0]
    text_x = (w - text_size[0]) // 2
    text_y = 80
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (text_x - 20, text_y - text_size[1] - 20),
                  (text_x + text_size[0] + 20, text_y + 10),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, dst=frame)
    cv2.putText(frame, txt, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, FALL_FONT_SCALE, color,
                FALL_FONT_THICKNESS, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (w - 1, 8), color, -1)
    cv2.rectangle(frame, (0, h - 8), (w - 1, h - 1), color, -1)


def draw_trajectory_lines(frame, is_falling=False):
    """Draw the motion trajectories of all people on the current frame. Fallen people use thick red lines; normal people use thin gray lines."""
    for tid, traj in traj_history.items():
        if len(traj) < 2:
            continue
        points = [(int(t[0]), int(t[1])) for t in traj]
        # Determine whether this person has currently fallen
        falling = (tid in last_fall_frame and
                   last_fall_frame.get(tid, -999) + FALL_HANGOVER_FRAMES >= traj[-1][4])
        color = TRAJ_LINE_FALL_COLOR if falling else TRAJ_LINE_NORMAL_COLOR
        thick = TRAJ_LINE_FALL_THICK if falling else TRAJ_LINE_NORMAL_THICK
        # Mark the latest position with a small circle
        cv2.circle(frame, points[-1], radius=4, color=color, thickness=-1)
        # Draw the polyline
        for i in range(1, len(points)):
            cv2.line(frame, points[i - 1], points[i], color, thickness=thick,
                     lineType=cv2.LINE_AA)


# Keyframe extraction is implemented by extract_event_keyframes (imported from scripts._common)


# ============================================================
# Main process
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Fall detection script — pose estimation + ByteTrack + trajectory analysis + lost-track compensation")
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE,
                        help="Input video path (required)")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT),
                        help=f"Output video path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--extract-keyframes", action="store_true", default=KEYFRAME_EXTRACT_ENABLED,
                        help="Automatically extract keyframes after a fall is detected (enabled by default)")
    parser.add_argument("--no-extract-keyframes", action="store_true",
                        help="Disable automatic keyframe extraction")
    parser.add_argument("--keyframe-range", type=int, default=KEYFRAME_RANGE,
                        help=f"Keyframe extraction range ±N frames (default: {KEYFRAME_RANGE})")
    parser.add_argument("--keyframe-step", type=int, default=KEYFRAME_STEP,
                        help=f"Keyframe extraction step (default: {KEYFRAME_STEP})")
    parser.add_argument("--keyframe-dir", type=str, default=KEYFRAME_OUTPUT_DIR,
                        help=f"Keyframe output directory (default: {KEYFRAME_OUTPUT_DIR})")
    args = parser.parse_args()

    if args.source is None:
        print("[X] Error: the input video path must be specified via --source")
        print("    Usage: python scripts/fall_detection.py --source <video_path>")
        sys.exit(1)

    VIDEO_INPUT = Path(args.source)
    VIDEO_OUTPUT = Path(args.output)
    VIDEO_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = (device == "cuda")
    print(f"[i] Inference device: {device.upper()}" + (" (FP16)" if half else ""))

    print(f"[i] Loading pose estimation model: {MODEL_NAME}")
    try:
        model = YOLO(MODEL_NAME)
    except Exception as e:
        print(f"[X] Failed to load model: {e}")
        sys.exit(1)

    cap = open_video(str(VIDEO_INPUT))
    props = get_video_props(cap)
    fps, frame_w, frame_h, total_frames = (props["fps"], props["width"],
                                            props["height"], props["total_frames"])
    print(f"[i] Video information: {frame_w}x{frame_h}, {fps:.1f} FPS, {total_frames} frames")

    tracker_yaml = str(TRACKER_CONFIG) if TRACKER_CONFIG.exists() else "bytetrack.yaml"
    print(f"[i] Tracker: {tracker_yaml}")
    print(f"[i] Trajectory analysis: center drop>{TRAJ_CENTER_DROP_RATIO*100:.0f}%H + AR change>{TRAJ_AR_CHANGE_RATIO}x")
    print(f"[i] Lost-track compensation: lost{LOST_PERSON_FRAMES}frames+near ground>{LOST_PERSON_GROUND_ZONE*100:.0f}%H+requires{LOST_PERSON_MIN_TRAJ}frames of trajectory history -> suspected fall")

    out = create_video_writer(str(VIDEO_OUTPUT), fps, (frame_w, frame_h))

    frame_idx = 0
    fall_frames = []
    suspect_frames = []

    print("\n[>] Starting frame-by-frame inference (tracking + trajectories + lost-track compensation)...")
    print("    (Press Q to stop early)\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame, conf=DET_CONF, iou=IOU_THRESHOLD,
            device=device, half=half, tracker=tracker_yaml,
            persist=True, verbose=False,
        )

        frame_has_fall = False
        active_ids_this_frame = set()

        for result in results:
            if result.keypoints is None or result.boxes is None:
                continue

            keypoints_data = result.keypoints.data
            boxes_data = result.boxes.data

            if result.boxes.id is not None:
                track_ids = extract_track_ids(result.boxes)
            else:
                track_ids = list(range(len(boxes_data)))

            for pi in range(len(keypoints_data)):
                kp_tensor = keypoints_data[pi]
                box_tensor = boxes_data[pi]
                tid = int(track_ids[pi])

                active_ids_this_frame.add(tid)
                last_active_frame[tid] = frame_idx

                keypoints_xy = kp_tensor[:, :2].cpu().numpy()
                kpt_conf = kp_tensor[:, 2].cpu().numpy()

                x1, y1, x2, y2 = box_tensor[:4].cpu().numpy()
                bbox_w, bbox_h = x2 - x1, y2 - y1

                # Record trajectory
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                traj_history[tid].append((cx, cy, bbox_w, bbox_h, frame_idx))
                last_known_bbox[tid] = (x1, y1, x2, y2)

                # Dual-channel assessment
                pose_fall, _ = is_fall_by_pose(keypoints_xy, bbox_w, bbox_h)
                traj_fall = is_fall_by_trajectory(tid, frame_idx, frame_h)
                is_fall_now = pose_fall or traj_fall
                confirmed_fall = should_display_fall(tid, frame_idx, is_fall_now)

                if confirmed_fall:
                    frame_has_fall = True

                draw_skeleton(frame, keypoints_xy, kpt_conf, confirmed_fall,
                              (x1, y1, x2, y2), track_id=tid)

        # ---- Draw trajectory lines (all people) ----
        draw_trajectory_lines(frame)

        # ---- Lost-track compensation ----
        global last_global_fall_frame
        lost_fall_active = False
        all_known_ids = set(last_active_frame.keys())
        for tid in all_known_ids - active_ids_this_frame:
            if check_lost_person_fall(tid, frame_idx, frame_h):
                lost_fall_active = True
                suspect_frames.append(frame_idx)
                if tid in last_known_bbox:
                    lx1, ly1, lx2, ly2 = [int(v) for v in last_known_bbox[tid]]
                    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2),
                                  SUSPECT_BOX_COLOR, thickness=2)
                    cv2.putText(frame, f"ID:{tid} SUSPECT", (lx1, ly1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, SUSPECT_BOX_COLOR, 2)

        # ---- Banner ----
        global_fall_active = (frame_idx - last_global_fall_frame <= FALL_HANGOVER_FRAMES)
        if frame_has_fall:
            draw_fall_banner(frame)
            fall_frames.append(frame_idx)
        elif lost_fall_active:
            draw_fall_banner(frame, is_suspect=True)
        elif global_fall_active:
            draw_fall_banner(frame)

        out.write(frame)
        frame_idx += 1

        if frame_idx % max(1, int(fps)) == 0 or frame_idx == total_frames:
            pct = frame_idx / total_frames * 100 if total_frames else 0
            print(f"    Progress: {frame_idx}/{total_frames} ({pct:.1f}%)  "
                  f"| Falls: {len(fall_frames)} | Suspected: {len(suspect_frames)}", end="\r")

        if not show_frame(frame, "Fall Detection (press Q to quit)", "q"):
            print("\n[!] Stopped early by user.")
            break

    cleanup_resources(cap, out)

    print("\n\n[OK] Processing completed!")
    print(f"    Total frames: {frame_idx}")
    print(f"    Confirmed fall frames: {len(fall_frames)}")
    print(f"    Suspected frames from lost-track compensation: {len(suspect_frames)}")
    print(f"    Output video: {VIDEO_OUTPUT}")
    if fall_frames:
        print(f"    Fall frame indices: {fall_frames}")
    if suspect_frames:
        print(f"    Suspected frame indices (first 30): {suspect_frames[:30]}{'...' if len(suspect_frames)>30 else ''}")
    if fall_frames or suspect_frames:
        all_fall = sorted(set(fall_frames + suspect_frames))
        print(f"\n[Tip] Please select the clearest fall frames from '{VIDEO_OUTPUT.name}' and review them.")
        print(f"      Recommended range: #{min(all_fall)} ~ #{max(all_fall)}")

        # ---- Automatic keyframe extraction ----
        do_extract = args.extract_keyframes and not args.no_extract_keyframes
        if do_extract:
            target_frames = fall_frames if fall_frames else suspect_frames
            extract_event_keyframes(
                video_path=VIDEO_OUTPUT,
                event_frames=target_frames,
                output_dir=args.keyframe_dir,
                range_frames=args.keyframe_range,
                step=args.keyframe_step,
                label="fall",
            )
    else:
        print("\n[!] No fall frames detected.")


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
