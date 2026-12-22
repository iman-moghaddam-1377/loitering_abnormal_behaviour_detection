"""
Internal shared utilities for detection scripts.

This module centralises common boilerplate used across `scripts/fall_detection.py`,
`scripts/running_detection.py` and `scripts/intrusion_detection.py`:

- PROJECT_ROOT detection
- Video source opening & validation
- VideoWriter creation
- Track ID extraction (torch / numpy compatibility)
- Keyboard display loop helper
- Keyframe extraction
- Tracker config fallback

"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

# ------------------------------------------------------------------
#  Project root
# ------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------
#  Video I/O helpers
# ------------------------------------------------------------------
def open_video(source: Union[str, Path]) -> cv2.VideoCapture:
    """Open a video file and return a VideoCapture handle.
    Exits with code 1 on failure."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        print(f"[X] Unable to open video: {source}")
        sys.exit(1)
    return cap


def get_video_props(cap: cv2.VideoCapture) -> dict:
    """Read FPS, width, height and total frame count from an opened capture."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return {"fps": fps, "width": w, "height": h, "total_frames": total}


def create_video_writer(output_path: Union[str, Path],
                        fps: float,
                        size: Tuple[int, int]) -> cv2.VideoWriter:
    """Create an MP4 VideoWriter. Exits with code 1 on failure."""
    fourcc = getattr(cv2, "VideoWriter_fourcc")(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, size)
    if not writer.isOpened():
        print(f"[X] Unable to create output video: {output_path}")
        sys.exit(1)
    return writer


# ------------------------------------------------------------------
#  Track ID extraction (works with torch.Tensor or numpy.ndarray)
# ------------------------------------------------------------------
def extract_track_ids(boxes) -> List[int]:
    """Extract integer track IDs from ultralytics boxes."""
    ids_obj = boxes.id
    if ids_obj is None:
        return list(range(len(boxes.data)))

    try:
        cpu_fn = getattr(ids_obj, "cpu", None)
        if cpu_fn is not None:
            arr = cpu_fn()
            numpy_fn = getattr(arr, "numpy", None)
            if numpy_fn is not None:
                arr = numpy_fn()
            return list(np.asarray(arr).astype(int))
        return list(np.asarray(ids_obj).astype(int))
    except Exception:
        return list(np.asarray(ids_obj).astype(int))


# ------------------------------------------------------------------
#  Tracker config fallback
# ------------------------------------------------------------------
def resolve_tracker(tracker_candidate: Union[str, Path],
                    default: str = "bytetrack.yaml") -> str:
    """Return the tracker YAML path if it exists, otherwise fall back to builtin."""
    p = Path(str(tracker_candidate))
    if p.exists():
        print(f"[i] Tracker Configuration: {tracker_candidate} (Custom)")
        return str(tracker_candidate)
    print(f"[i] Tracker Configuration '{tracker_candidate}' Does not exist, falling back to built-in {default}")
    return default


# ------------------------------------------------------------------
#  Keyboard display loop helper
# ------------------------------------------------------------------
def show_frame(frame: np.ndarray,
               window_name: str = "Detection",
               quit_key: str = "q") -> bool:
    """Show a frame and check for quit key. Returns False when user wants to quit."""
    try:
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(quit_key):
            return False
    except cv2.error:
        pass
    return True


# ------------------------------------------------------------------
#  Keyframe extraction (generic version)
# ------------------------------------------------------------------
def extract_event_keyframes(video_path: Union[str, Path],
                            event_frames: List[int],
                            output_dir: Union[str, Path],
                            label: str = "event",
                            range_frames: int = 10,
                            step: int = 2) -> List[Path]:
    """
    Extract keyframes around detected events from an already-written output video.

    Parameters
    ----------
    video_path : Path to the output video.
    event_frames : Sorted list of frame numbers where events occurred.
    output_dir : Directory to save PNG keyframes.
    label : Filename prefix (e.g. "fall" → fall_0001.png).
    range_frames : How many frames before/after the first event frame to include.
    step : Frame step when saving.

    Returns
    -------
    List of saved file paths.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        print(f"[X] Keyframe extraction failed: Video does not exist {video_path}")
        return []

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first_event = min(event_frames)
    start = max(0, first_event - range_frames)
    end = min(total - 1, first_event + range_frames)

    print(f"\n[Keyframe Extraction] First Alert Frame #{first_event}, scope [{start}, {end}], Step length {step}")
    extracted = []
    for fn in range(start, end + 1, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
        ret, frame = cap.read()
        if not ret:
            print(f"  Warning: Unable to read frame #{fn}")
            continue
        out_path = output_dir / f"{label}_{fn:04d}.png"
        cv2.imwrite(str(out_path), frame)
        extracted.append(out_path)
        print(f"  Saved: {out_path.name}")

    cap.release()
    print(f"[Keyframe extraction] complete, total {len(extracted)} open → {output_dir}/")
    return extracted


# ------------------------------------------------------------------
#  Resource cleanup
# ------------------------------------------------------------------
def cleanup_resources(cap: Optional[cv2.VideoCapture] = None,
                      out: Optional[cv2.VideoWriter] = None) -> None:
    """Safely release capture / writer and destroy OpenCV windows."""
    if cap is not None:
        cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
