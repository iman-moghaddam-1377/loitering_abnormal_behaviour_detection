"""
Loitering detection for crowd-abnormal-behavior-detection.

Pipeline:
    YOLO person detection -> ByteTrack IDs -> trajectory/dwell-time analysis

This is a rule-based baseline. It flags prolonged, spatially constrained movement
inside a monitoring region; it does not determine intent or prove suspiciousness.
Run from the repository root:
    python scripts/loitering_detection.py --source assets/loitering.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO


# A 2D image coordinate represented as (x, y), measured in pixels.
Point = Tuple[float, float]


# Convert numeric source values to integers so values such as '0' select a webcam.
# Keep file paths and stream URLs as strings.
def parse_source(value: str) -> Union[int, str]:
    return int(value) if value.isdigit() else value


# Build the monitoring region from either a JSON file or coordinates supplied on the command line.
# The returned polygon is converted to image-pixel coordinates and clipped to the frame.
def load_polygon(zone_file: Optional[str], zone_points: Optional[str],
                 width: int, height: int) -> Optional[np.ndarray]:
    """Load a polygon from JSON or 'x,y;x,y;...' CLI syntax."""
    # Store the polygon vertices temporarily before validating and converting them.
    raw = None

    # Explicit command-line coordinates take priority over a polygon file.
    if zone_points:
        pts = []
        for item in zone_points.split(";"):
            x, y = item.split(",")
            pts.append([float(x.strip()), float(y.strip())])
        raw = pts

    # Read a saved zone definition. Several common JSON key names are supported
    # to make the script compatible with different zone-selector formats.
    elif zone_file:
        with open(zone_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            raw = data
        elif isinstance(data, dict):
            for key in ("polygon", "points", "vertices", "zone"):
                if key in data and isinstance(data[key], list):
                    raw = data[key]
                    break
            if raw is None and isinstance(data.get("zones"), list) and data["zones"]:
                first = data["zones"][0]
                if isinstance(first, dict):
                    raw = first.get("points") or first.get("polygon")
                elif isinstance(first, list):
                    raw = first

        if raw is None:
            raise ValueError(
                "Zone file structure not recognized. Use the polygon/points key "
                "or provide --zone-points."
            )

    # No region was supplied; the caller will treat the entire frame as the ROI.
    if raw is None:
        return None

    # Normalize the input into an N-by-2 array of floating-point vertices.
    polygon = np.asarray(raw, dtype=np.float32).reshape(-1, 2)
    if len(polygon) < 3:
        raise ValueError("At least three points are required to define a region.")

    # Coordinates in [0,1] are treated as normalized; otherwise as pixels.
    if np.max(np.abs(polygon)) <= 1.0:
        polygon[:, 0] *= width
        polygon[:, 1] *= height

    polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
    return polygon.astype(np.int32)


# Test whether a person's representative foot point lies inside the monitoring region.
# If no polygon is configured, every detected person is considered inside the ROI.
def inside_polygon(point: Point, polygon: Optional[np.ndarray]) -> bool:
    if polygon is None:
        return True
    return cv2.pointPolygonTest(
        polygon, (float(point[0]), float(point[1])), False
    ) >= 0


# Keep the temporal and trajectory measurements for one ByteTrack identity.
# A separate TrackState instance is maintained for each active track ID.
@dataclass
# first_inside starts the continuous dwell-time interval inside the ROI.
# points stores recent (video_time, x, y) foot-point samples for trajectory analysis.
# alerted and last_alert prevent repeated event records from being emitted too frequently.
# The normalized feature fields are updated on every frame while the person is inside.
class TrackState:
    first_inside: Optional[float] = None
    last_seen: float = 0.0
    points: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=600)
    )
    alerted: bool = False
    last_alert: float = -1e9
    dwell_seconds: float = 0.0
    score: float = 0.0
    mean_speed_norm: float = 0.0
    path_norm: float = 0.0
    radius_norm: float = 0.0
    loitering: bool = False


# Extract motion characteristics from the recent trajectory.
# All spatial measurements are normalized by the frame diagonal, making thresholds
# less dependent on the input video's resolution.
def trajectory_features(points: Sequence[Tuple[float, float, float]],
                        diagonal: float) -> Tuple[float, float, float, float]:
    """Return path length, radius, mean speed and path/net efficiency in normalized units."""
    if len(points) < 2:
        return 0.0, 0.0, 0.0, 1.0

    # Separate timestamps from image coordinates for the calculations below.
    arr = np.asarray(points, dtype=np.float64)
    xy = arr[:, 1:3]
    ts = arr[:, 0]

    # Compute the distance between consecutive trajectory samples.
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    path = float(np.sum(steps))
    elapsed = max(float(ts[-1] - ts[0]), 1e-6)
    net = float(np.linalg.norm(xy[-1] - xy[0]))

    # The radius measures how far the trajectory spreads around its center.
    center = np.mean(xy, axis=0)
    radius = float(np.max(np.linalg.norm(xy - center, axis=1)))
    mean_speed = path / elapsed

    path_norm = path / max(diagonal, 1.0)
    radius_norm = radius / max(diagonal, 1.0)
    speed_norm = mean_speed / max(diagonal, 1.0)
    # A low ratio means the person traveled along a winding or repetitive path
    # while ending relatively close to the starting point.
    efficiency = net / max(path, 1e-6)

    return path_norm, radius_norm, speed_norm, efficiency


# Define the command-line interface and all configurable detection thresholds.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="YOLO + ByteTrack + trajectory-based loitering detection"
    )
    parser.add_argument("--source", required=True,
                        help="Video path, webcam index (0), or RTSP URL")
    parser.add_argument("--output", default="outputs/loitering_result.mp4",
                        help="Annotated output video")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="Ultralytics model weights (default: yolov8n.pt)")
    parser.add_argument("--tracker", default="bytetrack.yaml",
                        help="Ultralytics tracker YAML")
    parser.add_argument("--device", default="",
                        help="Device: blank=auto, cpu, 0, etc.")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="YOLO person confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--trail-length", type=int, default=100,
                        help="Maximum number of recent trajectory points to draw per person")
    parser.add_argument("--no-trails", action="store_true",
                        help="Disable drawing person movement trajectories")
    parser.add_argument("--zone", default=None,
                        help="Optional polygon JSON file")
    parser.add_argument("--zone-points", default=None,
                        help='Optional polygon: "x1,y1;x2,y2;x3,y3"')
    parser.add_argument("--min-dwell", type=float, default=10.0,
                        help="Minimum continuous dwell time in seconds")
    parser.add_argument("--window", type=float, default=20.0,
                        help="Trajectory analysis window in seconds")
    parser.add_argument("--max-speed", type=float, default=0.060,
                        help="Maximum mean speed, fraction of frame diagonal per second")
    parser.add_argument("--max-radius", type=float, default=0.045,
                        help="Maximum trajectory radius, fraction of frame diagonal")
    parser.add_argument("--min-path", type=float, default=0.025,
                        help="Minimum accumulated movement, fraction of frame diagonal")
    parser.add_argument("--max-efficiency", type=float, default=0.45,
                        help="Low net-displacement/path ratio indicates pacing/looping")
    parser.add_argument("--forget-after", type=float, default=3.0,
                        help="Remove tracks not seen for this many seconds")
    parser.add_argument("--alert-repeat", type=float, default=15.0,
                        help="Seconds between repeated alerts for the same track")
    parser.add_argument("--no-display", action="store_true",
                        help="Do not open an OpenCV display window")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save annotated video")
    parser.add_argument("--events", default="outputs/loitering_events.json",
                        help="JSON event log path")
    return parser


# Main processing pipeline: initialize inputs, track people, analyze their movement,
# render the results, and save the detected loitering events.
def main() -> None:
    # Parse runtime options before loading the model or opening the video source.
    args = build_parser().parse_args()

    if args.min_dwell <= 0 or args.window <= 0:
        raise SystemExit("--min-dwell and --window must be greater than zero.")

    # Accept a video file, stream URL, or numeric camera index.
    source = parse_source(args.source)
    # Load the selected YOLO model, which is used to detect people in each frame.
    model = YOLO(args.model)

    # Open the input source and read its basic video properties.
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Error: Failed to open video input: {args.source}")

    # Use the video's frame rate to derive media timestamps for dwell-time analysis.
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps < 1:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise SystemExit("The video dimensions cannot be read.")

    # The frame diagonal is the reference scale for resolution-independent motion features.
    diagonal = math.hypot(width, height)
    # Convert the configured ROI polygon to pixel coordinates for this video resolution.
    polygon = load_polygon(args.zone, args.zone_points, width, height)

    output_path = Path(args.output)
    events_path = Path(args.events)
    if not args.no_save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.parent.mkdir(parents=True, exist_ok=True)

    # Create an output writer only when saving annotated video is enabled.
    writer = None
    if not args.no_save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise SystemExit(f"Error creating a file: {output_path}")

    # TrackState is created automatically the first time a new tracking ID appears.
    states: Dict[int, TrackState] = defaultdict(TrackState)
    events: List[dict] = []
    frame_index = 0
    start_clock = time.time()

    print("[INFO] Loitering detector started")
    print(f"[INFO] Model: {args.model} | Tracker: {args.tracker}")
    print(f"[INFO] Video: {width}x{height} @ {fps:.2f} FPS")
    print(f"[INFO] Min dwell: {args.min_dwell:.1f}s | ROI: "
          f"{'custom polygon' if polygon is not None else 'whole frame'}")

    # Process frames until the source ends or the user requests to quit.
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_index += 1
            # Use media time (frame index / FPS), not wall-clock processing time.
            now = frame_index / fps

            if polygon is not None:
                cv2.polylines(frame, [polygon], True, (0, 200, 255), 2)
                overlay = frame.copy()
                cv2.fillPoly(overlay, [polygon], (0, 200, 255))
                frame = cv2.addWeighted(overlay, 0.08, frame, 0.92, 0)

            # Run YOLO detection and ByteTrack association on the current frame.
            # persist=True keeps tracker identities consistent across consecutive frames.
            # classes=[0] restricts detection to the person class in the COCO label set.
            track_kwargs = dict(
                source=frame,
                persist=True,
                tracker=args.tracker,
                classes=[0],
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )
            if args.device:
                track_kwargs["device"] = args.device

            # Update detections and track IDs using the configured tracker.
            results = model.track(**track_kwargs)
            active_ids = set()

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                if boxes.id is not None:
                    xyxy = boxes.xyxy.cpu().numpy()
                    ids = boxes.id.int().cpu().tolist()
                    confs = boxes.conf.cpu().tolist()

                    # Process each detected person together with its persistent track ID.
                    for box, track_id, confidence in zip(xyxy, ids, confs):
                        x1, y1, x2, y2 = map(float, box)
                        # Bottom-center approximates the person's ground-contact point.
                        foot = ((x1 + x2) / 2.0, y2)
                        active_ids.add(int(track_id))
                        # Retrieve this person's temporal state and refresh its last-seen time.
                        state = states[int(track_id)]
                        state.last_seen = now

                        # A person outside the ROI must not accumulate dwell time or trigger an alert.
                        if not inside_polygon(foot, polygon):
                            state.first_inside = None
                            state.points.clear()
                            state.alerted = False
                            state.loitering = False
                            label = f"ID {track_id} | OUTSIDE ROI"
                            color = (150, 150, 150)
                        # Start a new inside-ROI interval when the person enters the monitoring region.
                        else:
                            if state.first_inside is None:
                                state.first_inside = now
                                state.points.clear()
                                state.alerted = False

                            # Add the current foot position and timestamp to the trajectory history.
                            state.points.append((now, foot[0], foot[1]))
                            # Keep only the recent analysis window.
                            while state.points and now - state.points[0][0] > args.window:
                                state.points.popleft()

                            # Dwell time is the elapsed video time since the person entered the ROI.
                            state.dwell_seconds = max(0.0, now - state.first_inside)
                            path_n, radius_n, speed_n, efficiency = trajectory_features(
                                list(state.points), diagonal
                            )
                            state.path_norm = path_n
                            state.radius_norm = radius_n
                            state.mean_speed_norm = speed_n

                            # Evaluate the four behavioral conditions used by the rule-based detector.
                            # A candidate must move enough to avoid treating a completely stationary
                            # person as loitering, while remaining relatively slow and spatially limited.
                            enough_motion = path_n >= args.min_path
                            spatially_confined = radius_n <= args.max_radius
                            repetitive_motion = efficiency <= args.max_efficiency
                            not_running = speed_n <= args.max_speed

                            # A loitering candidate must remain in the ROI for long enough,
                            # show some movement, and either stay spatially confined or
                            # repeatedly move without meaningful net displacement.
                            # Combine dwell time and trajectory conditions into a loitering candidate.
                            # The person must stay long enough, move a minimum distance, remain slow,
                            # and either stay within a small area or show repetitive movement.
                            candidate = (
                                state.dwell_seconds >= args.min_dwell
                                and enough_motion
                                and not_running
                                and (spatially_confined or repetitive_motion)
                            )

                            # Convert dwell duration into a bounded score; the score saturates
                            # after twice the minimum required dwell time.
                            dwell_score = min(state.dwell_seconds / args.min_dwell, 2.0) / 2.0
                            # Reward sufficient accumulated movement, with a maximum score of 1.
                            movement_score = min(path_n / max(args.min_path * 3, 1e-6), 1.0)
                            # Give full credit when the trajectory is spatially confined or repetitive.
                            confinement_score = 1.0 if (spatially_confined or repetitive_motion) else 0.0
                            # Weighted loitering score: dwell duration contributes 45%,
                            # accumulated movement 30%, and spatial/repetitive behavior 25%.
                            # This score describes rule-based evidence; it is not a probability.
                            state.score = 0.45 * dwell_score + 0.30 * movement_score + 0.25 * confinement_score
                            state.loitering = bool(candidate)

                            # Highlight a candidate and record an event when the repeat-alert
                            # interval has elapsed or this is the first alert for the track.
                            if state.loitering:
                                color = (0, 0, 255)
                                label = (f"LOITER? ID {track_id} "
                                         f"{state.dwell_seconds:.1f}s S:{state.score:.2f}")
                                if (not state.alerted or
                                        now - state.last_alert >= args.alert_repeat):
                                    # Store the frame/time, track identity, score, trajectory features,
                                    # and bounding box so the event can be reviewed or evaluated later.
                                    event = {
                                        "frame": frame_index,
                                        "time_seconds": round(now, 3),
                                        "track_id": int(track_id),
                                        "dwell_seconds": round(state.dwell_seconds, 3),
                                        "score": round(state.score, 4),
                                        "mean_speed_norm": round(speed_n, 6),
                                        "trajectory_path_norm": round(path_n, 6),
                                        "trajectory_radius_norm": round(radius_n, 6),
                                        "net_path_efficiency": round(efficiency, 6),
                                        "bbox": [round(x, 1) for x in (x1, y1, x2, y2)],
                                    }
                                    events.append(event)
                                    state.alerted = True
                                    state.last_alert = now
                                    print(f"[ALERT] Possible loitering: ID={track_id}, "
                                          f"time={now:.1f}s, dwell={state.dwell_seconds:.1f}s")
                            # Keep ordinary in-ROI tracks visible without marking them as loitering.
                            else:
                                color = (0, 200, 0)
                                label = (f"ID {track_id} | dwell {state.dwell_seconds:.1f}s "
                                         f"| speed {speed_n:.3f}")

                        # Draw the detection box, the foot-point anchor, and its status label.
                        cv2.rectangle(frame, (int(x1), int(y1)),
                                      (int(x2), int(y2)), color, 2)
                        cv2.circle(frame, (int(foot[0]), int(foot[1])), 4, color, -1)
                        cv2.putText(frame, label, (int(x1), max(22, int(y1) - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

                        # Draw the recent movement path for this person's track ID.
                        # The same bottom-center points are used by the loitering logic.
                        if not args.no_trails and args.trail_length > 1 and len(state.points) >= 2:
                            trail_points = list(state.points)[-args.trail_length:]
                            trail = np.asarray(
                                [(int(px), int(py)) for _, px, py in trail_points],
                                dtype=np.int32
                            ).reshape((-1, 1, 2))
                            cv2.polylines(frame, [trail], False, color, 2,
                                          lineType=cv2.LINE_AA)

            # Forget lost tracks after a short grace period.
            # Remove tracks that have not been observed for the configured grace period.
            # This prevents old trajectory state from remaining indefinitely in memory.
            stale_ids = [
                tid for tid, st in states.items()
                if now - st.last_seen > args.forget_after
            ]
            for tid in stale_ids:
                del states[tid]

            # Add a compact status overlay showing the current media time and event count.
            cv2.putText(frame, f"LOITERING MONITOR | t={now:.1f}s",
                        (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            cv2.putText(frame, f"Tracks: {len(active_ids)} | Alerts: {len(events)}",
                        (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 2)

            # Save the annotated frame when output-video writing is enabled.
            if writer is not None:
                writer.write(frame)

            # Display the frame interactively unless --no-display was specified.
            if not args.no_display:
                cv2.imshow("Loitering Detection - press Q to quit", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

    # Always release video and GUI resources, including when processing is interrupted.
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

        # Write all recorded loitering events to a JSON file for later inspection.
        with open(events_path, "w", encoding="utf-8") as f:
            json.dump(events, f, ensure_ascii=False, indent=2)

        # Report processing throughput using wall-clock time, independently of video timestamps.
        elapsed = max(time.time() - start_clock, 1e-6)
        print("\n[INFO] Processing finished")
        print(f"[INFO] Frames: {frame_index}")
        print(f"[INFO] Processing FPS: {frame_index / elapsed:.2f}")
        print(f"[INFO] Possible loitering event records: {len(events)}")
        print(f"[INFO] Event log: {events_path}")
        if writer is not None:
            print(f"[INFO] Output video: {output_path}")


# Run the pipeline only when this file is executed directly, not when imported as a module.
if __name__ == "__main__":
    main()
