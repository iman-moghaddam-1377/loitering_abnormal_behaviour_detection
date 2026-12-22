import argparse
import cv2
import json
import numpy as np
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from ultralytics import YOLO

try:
    from _common import PROJECT_ROOT
except ImportError:
    _root = Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from _common import PROJECT_ROOT

try:
    from shapely.geometry import Point, Polygon
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    print("⚠️  Warning: shapely is not installed; cv2.pointPolygonTest will be used instead.")
    print("    Recommended installation: pip install shapely")

# ============================================================
# Configuration parameters
# ============================================================
MODEL_PATH = "yolov8n.pt"          # YOLOv8 model weights path (n/s/m/l/x)
DETECTION_CONF = 0.35              # Detection confidence threshold (only detections above this value are kept)
PERSON_CLASS_ID = 0                # Pedestrian class ID (person=0 in the COCO dataset)
DEVICE = "cpu"                    # Inference device: "cuda" / "cpu" / "mps"

# --- Tracking parameters ---
TRACKER_CONFIG = "bytetrack.yaml"  # ByteTrack configuration file (use the built-in Ultralytics configuration)
TRACK_PERSIST = True               # Whether to persist tracking between frames (must be True for video)

# --- Trajectory parameters ---
TRAJECTORY_MAX_LENGTH = 50         # Maximum trajectory history length (frames)
TRAJECTORY_LINE_WIDTH = 2          # Trajectory line width
TRAJECTORY_COLOR = (0, 0, 255)     # Trajectory color BGR (red)

# --- Intrusion-detection robustness parameters ---
INTRUSION_CONFIRM_FRAMES = 3   # Intrusion is confirmed only after remaining inside the zone for N consecutive frames
INTRUSION_HANGOVER_FRAMES = 15 # Keep the alert active for N frames after triggering (to prevent flickering)

# Global intrusion state (key=tid)
_intrusion_history: Dict[int, int] = {}
_intrusion_hangover: Dict[int, int] = {}
_intrusion_was_triggered: set = set()  # IDs already recorded in the JSON log


def update_intrusion_state(tid: int, in_zone: bool) -> bool:
    """
    Update intrusion state and return whether the person should be marked as an intruder.

    Uses a dual-window "confirmation + hold" strategy:
    - Trigger only after remaining inside the zone for INTRUSION_CONFIRM_FRAMES consecutive frames
    - Keep the alert active for INTRUSION_HANGOVER_FRAMES frames after triggering before clearing it
    """
    history = _intrusion_history
    hangover = _intrusion_hangover

    if in_zone:
        history[tid] = history.get(tid, 0) + 1
        if history[tid] >= INTRUSION_CONFIRM_FRAMES:
            hangover[tid] = INTRUSION_HANGOVER_FRAMES
            return True
    else:
        history[tid] = 0

    # Continue marking the person as an intruder during the hangover period
    if hangover.get(tid, 0) > 0:
        hangover[tid] -= 1
        return True

    return False

# --- Color scheme: two-level color coding ---
COLOR_NORMAL_BOX = (0, 255, 0)        # Green (normal pedestrian)
COLOR_INTRUSION_BOX = (0, 0, 255)     # Red (intruder)
COLOR_ZONE_NORMAL = (255, 0, 255)     # Purple (zone unoccupied)
COLOR_ZONE_TRIGGERED = (0, 0, 255)    # Red (zone intruded)
COLOR_ZONE_FILL_NORMAL = (0, 255, 255)    # Yellow fill
COLOR_ZONE_FILL_TRIGGERED = (0, 100, 255) # Orange-red fill

# --- Display parameters ---
BOX_THICKNESS_NORMAL = 2           # Normal detection box line width
BOX_THICKNESS_INTRUSION = 3        # Intrusion detection box line width
ZONE_THICKNESS_NORMAL = 2          # Normal zone border width
ZONE_THICKNESS_TRIGGERED = 4       # Zone border width when triggered
ZONE_FILL_ALPHA = 0.3              # Restricted-zone fill opacity (0~1)
FONT_SCALE = 0.6                   # Font size
FONT_THICKNESS = 2                 # Font thickness
BANNER_HEIGHT = 60                 # Alert banner height

# --- Input/output parameters ---
# Default: the user must specify --source; otherwise, 0 (camera) is used
DEFAULT_VIDEO_SOURCE = None
DEFAULT_OUTPUT_PATH = str(PROJECT_ROOT / "outputs" / "intrusion_demo.mp4")
DEFAULT_ZONE_CONFIG = str(PROJECT_ROOT / "configs" / "forbidden_zone.example.json")
OUTPUT_FPS = 30                    # Output video frame rate
OUTPUT_SIZE = None                 # Output video size (w, h); None uses the original size

# --- Runtime parameters ---
DISPLAY_WINDOW_NAME = "Intrusion Detection - YOLOv8 + ByteTrack"
DISPLAY_SCALE = 1.0                # Display scale (for high-resolution videos)
PAUSE_ON_ALARM = False             # Whether to pause on the first intrusion
SHOW_FPS = True                    # Whether to display FPS on the frame


# ============================================================================
# [Restricted-area definition] — Example polygon vertices (used only when --zone is not specified)
# ============================================================================
# Note: coordinates are pixel coordinates (x, y), with the origin at the top-left corner
# Adjust the following coordinates according to your video's actual resolution, or configure the area using tools/zone_selector.py
# Example: a rectangular area slightly below the center of the frame (for 1280x720)
FORBIDDEN_ZONE_POINTS = [
    (400, 300),
    (880, 300),
    (880, 600),
    (400, 600),
]

# More example areas (uncomment to use):
# Triangular area:
# FORBIDDEN_ZONE_POINTS = [(640, 100), (200, 600), (1080, 600)]

# Irregular quadrilateral:
# FORBIDDEN_ZONE_POINTS = [(300, 200), (900, 250), (1000, 500), (200, 550)]

# Right half of the frame:
# FORBIDDEN_ZONE_POINTS = [(960, 0), (1920, 0), (1920, 1080), (960, 1080)]


# ============================================================================
# Intrusion detection system class
# ============================================================================

class IntrusionDetectionSystem:
    """
    Restricted-area intrusion detection system

    Integrates YOLOv8 detection, ByteTrack tracking, trajectory recording, restricted-zone checks, and visualization.
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Initialize the detection system

        Args:
            config: Optional configuration dictionary that overrides default parameters
        """
        # ----- Load configuration -----
        self._init_config(config)

        # ----- Load YOLOv8 model -----
        print(f"[Initialization] Load YOLOv8 model: {self.cfg['model_path']}")
        self.model = YOLO(self.cfg["model_path"])
        self.model.to(self.cfg["device"])
        print(f"[Initialization] Model loaded successfully; device:: {self.cfg['device']}")

        # ----- Build restricted-area polygons -----
        raw_zones = self.cfg["forbidden_zone_points"]
        self.zones: List[dict] = self._init_zone_polygons(raw_zones)

        print(f"[Initialization] Number of restricted areas: {len(self.zones)}")
        for z in self.zones:
            print(f"  - {z['name']}: {len(z['points'])} vertices")

        # ----- Trajectory history storage: {track_id: deque of (cx, cy)} -----
        self.trajectories: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

        # ----- Frame counter -----
        self.frame_count = 0

        # ----- Video output -----
        self.video_writer = None

        print(f"[Initialization] Maximum trajectory length: {self.cfg['trajectory_max_length']} frames")
        print(f"[Initialization] Detection confidence threshold: {self.cfg['detection_conf']}")
        print("[Initialization] System ready ✅")

    # ------------------------------------------------------------------
    # Configuration management
    # ------------------------------------------------------------------

    def _init_config(self, user_config: Optional[dict]) -> None:
        """Merge user configuration with default configuration"""
        defaults = {
            "model_path": MODEL_PATH,
            "detection_conf": DETECTION_CONF,
            "person_class_id": PERSON_CLASS_ID,
            "device": DEVICE,
            "tracker_config": TRACKER_CONFIG,
            "track_persist": TRACK_PERSIST,
            "trajectory_max_length": TRAJECTORY_MAX_LENGTH,
            "trajectory_line_width": TRAJECTORY_LINE_WIDTH,
            "trajectory_color": TRAJECTORY_COLOR,
            "normal_box_color": COLOR_NORMAL_BOX,
            "intrusion_box_color": COLOR_INTRUSION_BOX,
            "zone_normal_color": COLOR_ZONE_NORMAL,
            "zone_triggered_color": COLOR_ZONE_TRIGGERED,
            "zone_fill_normal": COLOR_ZONE_FILL_NORMAL,
            "zone_fill_triggered": COLOR_ZONE_FILL_TRIGGERED,
            "box_thickness_normal": BOX_THICKNESS_NORMAL,
            "box_thickness_intrusion": BOX_THICKNESS_INTRUSION,
            "zone_thickness_normal": ZONE_THICKNESS_NORMAL,
            "zone_thickness_triggered": ZONE_THICKNESS_TRIGGERED,
            "font_scale": FONT_SCALE,
            "font_thickness": FONT_THICKNESS,
            "banner_height": BANNER_HEIGHT,
            "zone_fill_alpha": ZONE_FILL_ALPHA,
            "video_source": DEFAULT_VIDEO_SOURCE,
            "output_video_path": DEFAULT_OUTPUT_PATH,
            "output_fps": OUTPUT_FPS,
            "output_size": OUTPUT_SIZE,
            "display_window_name": DISPLAY_WINDOW_NAME,
            "display_scale": DISPLAY_SCALE,
            "pause_on_alarm": PAUSE_ON_ALARM,
            "show_fps": SHOW_FPS,
            "forbidden_zone_points": FORBIDDEN_ZONE_POINTS,
        }
        if user_config:
            defaults.update(user_config)
        self.cfg = defaults

    # ------------------------------------------------------------------
    # Zone management
    # ------------------------------------------------------------------

    def _init_zone_polygons(self, raw_zones) -> List[dict]:
        """
        Initialize polygon data for all restricted areas.

        Supported input formats:
          - [{"name": "z1", "points": [(x,y),...]}, ...]  (load_zone_config format)
          - [(x,y), ...]  (legacy hard-coded coordinates)

        Returns:
          [{"name": str, "points": list, "np": ndarray, "shapely": Polygon|None}, ...]
        """
        zones = []

        # Normalize to list of dicts
        if raw_zones and isinstance(raw_zones[0], dict):
            zone_dicts = raw_zones
        else:
            # Legacy: single polygon as list of tuples
            zone_dicts = [{"name": "zone_1", "points": raw_zones}]

        for zd in zone_dicts:
            pts = zd["points"]
            zone = {
                "name": zd.get("name", "zone"),
                "points": pts,
                "np": np.array(pts, dtype=np.int32),
            }
            if SHAPELY_AVAILABLE and len(pts) >= 3:
                zone["shapely"] = Polygon(pts)
            else:
                zone["shapely"] = None
            zones.append(zone)

        return zones

    def _point_in_zone(self, point: Tuple[float, float], zone: dict) -> bool:
        """Determine whether a point is inside a restricted area"""
        if zone["shapely"] is not None:
            return zone["shapely"].contains(Point(point))
        return cv2.pointPolygonTest(zone["np"], point, False) >= 0

    # ------------------------------------------------------------------
    # Zone checks
    # ------------------------------------------------------------------

    @staticmethod
    def _segments_intersect(p1, p2, q1, q2):
        """Check if line segments p1p2 and q1q2 intersect (handles collinear overlap)."""
        def _orient(a, b, c):
            val = (b[1] - a[1]) * (c[0] - b[0]) - (b[0] - a[0]) * (c[1] - b[1])
            if val == 0:
                return 0
            return 1 if val > 0 else 2

        def _on_segment(a, b, c):
            return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and
                    min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))

        o1 = _orient(p1, p2, q1)
        o2 = _orient(p1, p2, q2)
        o3 = _orient(q1, q2, p1)
        o4 = _orient(q1, q2, p2)

        if o1 != o2 and o3 != o4:
            return True
        if o1 == 0 and _on_segment(p1, p2, q1):
            return True
        if o2 == 0 and _on_segment(p1, p2, q2):
            return True
        if o3 == 0 and _on_segment(q1, q2, p1):
            return True
        if o4 == 0 and _on_segment(q1, q2, p2):
            return True
        return False

    def _trajectory_crosses_zone(self, track_id: int, zone: dict, current_point: Tuple[float, float]) -> bool:
        """Check if the segment from last stored position to current_point crosses into the zone."""
        traj = self.get_trajectory(track_id)
        if len(traj) == 0:
            return False

        p1 = traj[-1]  # last known position
        p2 = current_point

        if zone["shapely"] is not None:
            from shapely.geometry import LineString
            return LineString([p1, p2]).intersects(zone["shapely"])

        pts = zone["points"]
        n = len(pts)
        for i in range(n):
            if self._segments_intersect(p1, p2, pts[i], pts[(i + 1) % n]):
                return True
        return False

    def is_inside_any_zone(self, point: Tuple[float, float]) -> Tuple[bool, Optional[str]]:
        """
        Determine whether the given point is inside any restricted area.

        Args:
            point: (x, y) pixel coordinates

        Returns:
            (is_inside, zone_name) — zone_name is the name of the first matching zone; None if no zone matches
        """
        for zone in self.zones:
            if self._point_in_zone(point, zone):
                return True, zone["name"]
        return False, None

    # ------------------------------------------------------------------
    # Trajectory management
    # ------------------------------------------------------------------

    def update_trajectory(self, track_id: int, center: Tuple[int, int]) -> None:
        """
        Update the trajectory history for the specified ID

        Args:
            track_id: tracking ID
            center: center point in the current frame (cx, cy)
        """
        max_len = self.cfg["trajectory_max_length"]
        traj = self.trajectories[track_id]
        traj.append(center)
        # Keep trajectory length within the maximum limit
        if len(traj) > max_len:
            self.trajectories[track_id] = traj[-max_len:]

    def get_trajectory(self, track_id: int) -> List[Tuple[int, int]]:
        """Get the trajectory points for the specified ID"""
        return self.trajectories.get(track_id, [])

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def draw_forbidden_zone(self, frame: np.ndarray, triggered_zones: set) -> np.ndarray:
        """
        Draw all restricted areas, dynamically coloring each area according to whether it has been triggered.

        Args:
            frame: Input frame (modified in place)
            triggered_zones: Set of currently triggered zone names

        Returns:
            Rendered frame
        """
        for zone in self.zones:
            is_triggered = zone["name"] in triggered_zones

            if is_triggered:
                fill_color = self.cfg["zone_fill_triggered"]
                edge_color = self.cfg["zone_triggered_color"]
                edge_thickness = self.cfg["zone_thickness_triggered"]
            else:
                fill_color = self.cfg["zone_fill_normal"]
                edge_color = self.cfg["zone_normal_color"]
                edge_thickness = self.cfg["zone_thickness_normal"]

            overlay = frame.copy()
            cv2.fillPoly(overlay, [zone["np"]], fill_color)
            alpha = self.cfg["zone_fill_alpha"]
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            cv2.polylines(
                frame, [zone["np"]], isClosed=True,
                color=edge_color, thickness=edge_thickness, lineType=cv2.LINE_AA,
            )

        return frame

    def draw_trajectory(
        self, frame: np.ndarray, track_id: int
    ) -> np.ndarray:
        """
        Draw the motion trajectory for the specified ID (red polyline)

        Args:
            frame: current frame
            track_id: tracking ID

        Returns:
            Rendered frame
        """
        points = self.get_trajectory(track_id)
        if len(points) < 2:
            return frame

        pts_array = np.array(points, dtype=np.int32)
        color = self.cfg["trajectory_color"]
        thickness = self.cfg["trajectory_line_width"]

        # Draw segment by segment to create a gradient effect (older trajectory segments are darker)
        n = len(pts_array)
        for i in range(1, n):
            # Brighter closer to the current frame
            fade_factor = i / max(n - 1, 1)
            faded_color = tuple(
                int(c * (0.3 + 0.7 * fade_factor)) for c in color
            )
            cv2.line(
                frame,
                tuple(pts_array[i - 1]),
                tuple(pts_array[i]),
                faded_color,
                thickness,
                lineType=cv2.LINE_AA,
            )

        return frame

    def draw_detection_box(
        self,
        frame: np.ndarray,
        box_xyxy: Tuple[int, int, int, int],
        track_id: int,
        is_intruder: bool,
    ) -> np.ndarray:
        """
        Draw detection boxes and ID labels. Intruders use a thick red box + INTRUSION label.

        Args:
            frame: current frame
            box_xyxy: (x1, y1, x2, y2) bounding box
            track_id: tracking ID
            is_intruder: whether the person is an intruder

        Returns:
            Rendered frame
        """
        x1, y1, x2, y2 = box_xyxy

        if is_intruder:
            color = self.cfg["intrusion_box_color"]
            thickness = self.cfg["box_thickness_intrusion"]
            label = f"ID:{track_id} INTRUSION"
        else:
            color = self.cfg["normal_box_color"]
            thickness = self.cfg["box_thickness_normal"]
            label = f"ID:{track_id}"

        # Drawingbounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        # Label text + solid background bar
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, self.cfg["font_scale"], self.cfg["font_thickness"])
        label_y = max(y1 - th - 8, 0)
        cv2.rectangle(frame, (x1, label_y), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            frame, label, (x1 + 3, y1 - 5),
            font, self.cfg["font_scale"], (255, 255, 255),
            self.cfg["font_thickness"], lineType=cv2.LINE_AA,
        )

        return frame

    def draw_alert_banner(
        self, frame: np.ndarray, intruder_ids: set, frame_w: int, frame_idx: int
    ) -> np.ndarray:
        """
        Draw an alert banner at the top of the frame only when intruder_ids is not empty.

        Args:
            frame: current frame
            intruder_ids: Set of currently intruding track IDs
            frame_w: frame width
            frame_idx: frame index (used for flashing control)

        Returns:
            Rendered frame
        """
        if not intruder_ids:
            return frame

        banner_h = self.cfg["banner_height"]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame_w, banner_h), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        ids_str = ", ".join([f"ID:{tid}" for tid in sorted(intruder_ids)])
        text = f"[!] INTRUSION ALERT - {ids_str}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 1.0, 2)
        text_x = (frame_w - tw) // 2
        text_y = (banner_h + th) // 2
        cv2.putText(frame, text, (text_x, text_y), font, 1.0, (255, 255, 255), 2)

        # Flashing red dots on the left and right (toggle every 10 frames)
        if (frame_idx // 10) % 2 == 0:
            cv2.circle(frame, (30, banner_h // 2), 15, (0, 0, 255), -1)
            cv2.circle(frame, (frame_w - 30, banner_h // 2), 15, (0, 0, 255), -1)

        return frame

    def draw_info_panel(
        self, frame: np.ndarray, intruder_ids: List[int], fps: float
    ) -> np.ndarray:
        """
        Draw an information panel in the upper-left corner (intruder ID list + FPS)

        Args:
            frame: current frame
            intruder_ids: List of currently intruding track IDs
            fps: current frame rate

        Returns:
            Rendered frame
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = self.cfg["font_scale"]
        thickness = self.cfg["font_thickness"]

        # Panel background
        panel_x, panel_y = 10, 10
        line_height = 24
        num_lines = 2 + (len(intruder_ids) if intruder_ids else 1)
        panel_h = num_lines * line_height + 16
        panel_w = 320

        # Semi-transparent background
        sub_img = frame[panel_y : panel_y + panel_h, panel_x : panel_x + panel_w]
        if sub_img.size > 0:  # prevent out-of-bounds access
            white_bg = np.ones_like(sub_img, dtype=np.uint8) * 40
            cv2.addWeighted(sub_img, 0.3, white_bg, 0.7, 0, sub_img)
            frame[panel_y : panel_y + panel_h, panel_x : panel_x + panel_w] = sub_img

        # Title
        cv2.putText(
            frame,
            "--- Intrusion Status ---",
            (panel_x + 8, panel_y + 20),
            font,
            scale,
            (200, 200, 200),
            thickness,
            lineType=cv2.LINE_AA,
        )

        y_offset = panel_y + 44

        # Intruder ID list
        if intruder_ids:
            ids_str = ", ".join(str(i) for i in sorted(intruder_ids))
            cv2.putText(
                frame,
                f"[!] Intruders: [{ids_str}]",
                (panel_x + 8, y_offset),
                font,
                scale,
                (0, 0, 255),
                thickness,
                lineType=cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "[+] Clear: No Intruders",
                (panel_x + 8, y_offset),
                font,
                scale,
                (0, 255, 0),
                thickness,
                lineType=cv2.LINE_AA,
            )

        # FPS display
        if self.cfg["show_fps"]:
            y_offset += line_height
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (panel_x + 8, y_offset),
                font,
                scale,
                (200, 200, 200),
                thickness,
                lineType=cv2.LINE_AA,
            )

        return frame

    # ------------------------------------------------------------------
    # Core processing logic
    # ------------------------------------------------------------------

    def process_frame(
        self, frame: np.ndarray, results
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Process one frame: extract tracking results, detect intrusions, and draw visualizations

        Args:
            frame: Original frame (numpy array, BGR)
            results: ultralytics Results object (single-frame result from model.track)

        Returns:
            (annotated_frame, intruder_ids) tuple
        """
        current_intruders: set = set()       # intruding track IDs
        triggered_zones: set = set()          # triggered zone names
        frame_h, frame_w = frame.shape[:2]

        # Check whether detection results are available
        boxes_obj = results.boxes
        if boxes_obj is None or not hasattr(boxes_obj, "id") or boxes_obj.id is None:
            self.draw_forbidden_zone(frame, triggered_zones)
            return frame, []

        # Extract tracking data
        track_ids = boxes_obj.id.cpu().numpy().astype(int)
        boxes_xyxy = boxes_obj.xyxy.cpu().numpy().astype(int)
        classes = boxes_obj.cls.cpu().numpy().astype(int)
        confs = boxes_obj.conf.cpu().numpy()

        person_class = self.cfg["person_class_id"]
        person_data = []

        # --- Stage 1: determine intrusion status ---
        for i in range(len(track_ids)):
            cls = classes[i]
            conf = confs[i]
            tid = track_ids[i]
            x1, y1, x2, y2 = boxes_xyxy[i]

            if cls != person_class or conf < self.cfg["detection_conf"]:
                continue

            # Foot-center point check
            foot_x = (x1 + x2) / 2
            foot_y = float(y2)
            in_zone_raw, hit_zone = self.is_inside_any_zone((foot_x, foot_y))

            # Trajectory-entry check: an intersection between the segment from the previous-frame position to the current-frame position and the zone boundary also counts as an intrusion
            if not in_zone_raw:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                for zone in self.zones:
                    if self._trajectory_crosses_zone(tid, zone, (cx, cy)):
                        in_zone_raw = True
                        hit_zone = zone["name"]
                        break

            # Robustness check
            is_intruding = update_intrusion_state(tid, in_zone_raw)

            # JSON log: record on first trigger
            if is_intruding and tid not in _intrusion_was_triggered:
                _intrusion_was_triggered.add(tid)
                event = {
                    "frame": self.frame_count,
                    "event": "intrusion",
                    "tid": int(tid),
                    "zone": hit_zone or "unknown",
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "trigger_frames": INTRUSION_CONFIRM_FRAMES,
                }
                print(f"[EVENT] {json.dumps(event, ensure_ascii=False)}")

            if is_intruding:
                current_intruders.add(tid)
                if hit_zone:
                    triggered_zones.add(hit_zone)

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            person_data.append((tid, x1, y1, x2, y2, cx, cy, is_intruding))

        # --- Stage 2: drawing ---
        # 1. All restricted zones (each zone colored independently)
        self.draw_forbidden_zone(frame, triggered_zones)

        # 2. Pedestrian trajectories + detection boxes
        for tid, x1, y1, x2, y2, cx, cy, is_intruding in person_data:
            self.update_trajectory(tid, (cx, cy))
            self.draw_trajectory(frame, tid)
            self.draw_detection_box(frame, (x1, y1, x2, y2), tid, is_intruding)

        # 3. Alert banner
        self.draw_alert_banner(frame, current_intruders, frame_w, self.frame_count)

        return frame, list(current_intruders)

    # ------------------------------------------------------------------
    # Run main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Run the main intrusion-detection loop

        Process the video stream, run frame-by-frame inference, and display results.
        """
        source = self.cfg["video_source"]
        if source is None:
            print("[X] Error: specify --source with a video path or camera (0)")
            return
        print(f"[Runtime] Video source: {source}")

        # Run tracking inference (stream=True returns a generator frame by frame)
        results_gen = self.model.track(
            source=source,
            stream=True,
            persist=self.cfg["track_persist"],
            conf=self.cfg["detection_conf"],
            classes=[self.cfg["person_class_id"]],  # Detect pedestrians only
            tracker=self.cfg["tracker_config"],
            device=self.cfg["device"],
            verbose=False,  # Do not print per-frame logs
        )

        # Video writer initialization flag
        writer_initialized = False
        fps_start_time = time.time()
        fps_frame_count = 0
        current_fps = 0.0

        print("[Runtime] Starting video stream processing...")
        print("[Runtime] Press ESC to exit")
        print("-" * 50)

        try:
            for result in results_gen:
                self.frame_count += 1

                # Get the original frame
                frame = result.orig_img.copy()

                # Initialize the writer if the video needs to be saved
                if self.cfg["output_video_path"] and not writer_initialized:
                    h, w = frame.shape[:2]
                    if self.cfg["output_size"]:
                        w, h = self.cfg["output_size"]
                    fourcc = getattr(cv2, 'VideoWriter_fourcc')(*"mp4v")
                    self.video_writer = cv2.VideoWriter(
                        self.cfg["output_video_path"],
                        fourcc,
                        self.cfg["output_fps"],
                        (w, h),
                    )
                    if not self.video_writer.isOpened():
                        print(f"⚠️  Unable to create output video: {self.cfg['output_video_path']}")
                        self.video_writer = None
                    writer_initialized = True

                # Process the current frame
                annotated_frame, intruder_ids = self.process_frame(frame, result)

                # Draw the information panel
                annotated_frame = self.draw_info_panel(
                    annotated_frame, intruder_ids, current_fps
                )

                # Resize for display
                display_scale = self.cfg["display_scale"]
                if display_scale != 1.0:
                    h, w = annotated_frame.shape[:2]
                    new_w, new_h = int(w * display_scale), int(h * display_scale)
                    display_frame = cv2.resize(annotated_frame, (new_w, new_h))
                else:
                    display_frame = annotated_frame

                # Display frame
                cv2.imshow(self.cfg["display_window_name"], display_frame)

                # Save video
                if self.video_writer is not None:
                    self.video_writer.write(annotated_frame)

                # FPS calculation
                fps_frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed >= 1.0:
                    current_fps = fps_frame_count / elapsed
                    fps_frame_count = 0
                    fps_start_time = time.time()

                # Keyboard controls
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC key
                    print("\n[Exit] User pressed ESC; exiting...")
                    break
                elif key == ord(" "):  # Spacebar: pause/resume
                    print("⏸️  Paused; press any key to continue...")
                    cv2.waitKey(0)
                elif key == ord("s"):  # S key: take screenshot
                    screenshot_path = f"screenshot_{self.frame_count:06d}.jpg"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"📸 Screenshot saved: {screenshot_path}")

        except KeyboardInterrupt:
            print("\n[Exit] Interrupted by user...")
        except Exception as e:
            print(f"\n❌ Runtime error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """Release all resources"""
        print("[Cleanup] Releasing resources...")
        cv2.destroyAllWindows()
        if self.video_writer is not None:
            self.video_writer.release()
            print(f"[Cleanup] Video saved to: {self.cfg['output_video_path']}")
        print(f"[Cleanup] Total processed {self.frame_count} frames")
        print("[Cleanup] Program exiting ✅")


# ============================================================================
# Utility functions
# ============================================================================

def load_zone_config(json_path: str) -> List[dict]:
    """
    Load restricted-area configuration from a JSON file.

    Three formats are supported:
      1. Multi-zone format (output from zone_selector.py):
         {"zones": [{"zone_name": "...", "polygon": [[x,y],...]}, ...]}
      2. Single-zone format:
         {"zone_name": "...", "polygon": [[x,y], ...], ...}
      3. Plain-list format:
         [[x1, y1], [x2, y2], ...]

    Args:
        json_path: JSON configuration file path

    Returns:
        [{"name": str, "points": [(x1,y1),...]}, ...]
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    zones = []

    if isinstance(data, dict) and "zones" in data:
        # Multi-zone format
        for z in data["zones"]:
            zones.append({
                "name": z.get("zone_name", "zone"),
                "points": [tuple(p) for p in z["polygon"]],
            })
        print(f"[Zone] Loaded {len(zones)} zones from {json_path}")
        for z in zones:
            print(f"  - {z['name']}: {len(z['points'])} vertices")
    elif isinstance(data, dict) and "polygon" in data:
        # Single-zone format (backward compat)
        zones.append({
            "name": data.get("zone_name", "zone_1"),
            "points": [tuple(p) for p in data["polygon"]],
        })
        print(f"[Zone] Loaded single zone '{zones[0]['name']}' "
              f"({len(zones[0]['points'])} vertices) from {json_path}")
    elif isinstance(data, list):
        # Raw polygon list
        zones.append({"name": "zone_1", "points": [tuple(p) for p in data]})
        print(f"[Zone] Loaded raw polygon ({len(zones[0]['points'])} vertices) from {json_path}")
    else:
        raise ValueError(f"Unrecognized zone config format in {json_path}")

    return zones


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Intrusion Detection - YOLOv8 + ByteTrack"
    )
    parser.add_argument(
        "--source", type=str, default=DEFAULT_VIDEO_SOURCE,
        help="Input video path or 0 to use a camera (required)"
    )
    parser.add_argument(
        "--zone", type=str, default=None,
        help="Restricted-area JSON configuration path (generated by tools/zone_selector.py)."
             "If not specified, the example polygon in the script is used."
    )
    parser.add_argument(
        "--output", type=str, default=DEFAULT_OUTPUT_PATH,
        help=f"Output video path, or 'none' to disable saving (default: {DEFAULT_OUTPUT_PATH})"
    )
    args = parser.parse_args()

    if args.source is None:
        print("[X] Error: the input video path must be specified via --source")
        print("    Usage: python scripts/intrusion_detection.py --source <video_path> [--zone configs/forbidden_zone.json]")
        sys.exit(1)

    # Load zone config
    if args.zone:
        zone_points = load_zone_config(args.zone)
    else:
        print("[i] No --zone specified; using the example polygon in the script (for demonstration only; use zone_selector.py to configure the actual area)")
        zone_points = FORBIDDEN_ZONE_POINTS

    # Override defaults with CLI args
    config_overrides = {
        "video_source": args.source,
        "forbidden_zone_points": zone_points,
        "output_video_path": None if args.output.lower() == "none" else args.output,
    }

    print("=" * 55)
    print("   Intrusion Detection - YOLOv8 + ByteTrack")
    print("=" * 55)
    print(f"   Source: {args.source}")
    print(f"   Zone:   {args.zone or 'hardcoded (FORBIDDEN_ZONE_POINTS)'}")
    print(f"   Output: {config_overrides['output_video_path'] or 'disabled'}")
    print()

    system = IntrusionDetectionSystem(config_overrides)

    print()
    print("Controls:")
    print("   ESC  - Quit")
    print("   SPACE - Pause/Resume")
    print("   S    - Screenshot")
    print("-" * 55)
    print()

    system.run()


if __name__ == "__main__":
    import sys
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
