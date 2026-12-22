"""Measure pure detection FPS (no tracking overhead).

Usage:
    python tools/measure_fps.py --video <video_path> --weights <weights_path>
"""

import argparse
import time
import numpy as np
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Measure pure detection FPS")
    parser.add_argument("--video", type=str, required=True,
                        help="Enter video path")
    parser.add_argument("--weights", type=str, required=True,
                        help="YOLO Weight path (.pt)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Detection confidence threshold (default: 0.5)")
    parser.add_argument("--max-frames", type=int, default=300,
                        help="Test maximum frame rate (default: 300)")
    args = parser.parse_args()

    VIDEO = args.video
    WEIGHTS = args.weights
    CONF = args.conf
    MAX_FRAMES = args.max_frames

    model = YOLO(WEIGHTS)
    cap = cv2.VideoCapture(VIDEO)

    # Warmup — discard first few frames
    for _ in range(5):
        ret, frame = cap.read()
        if ret:
            model(frame, verbose=False, conf=CONF, classes=[0])

    # Reset to start
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    times = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.time()
        model(frame, verbose=False, conf=CONF, classes=[0])
        times.append(time.time() - t0)
        frame_count += 1
        if frame_count >= MAX_FRAMES:
            break

    cap.release()

    avg_ms = np.mean(times) * 1000
    fps = 1.0 / np.mean(times)

    print(f"Speed ​​Test Configuration: {WEIGHTS}")
    print(f"Test video: {VIDEO}")
    print(f"Frame rate processing: {len(times)}")
    print(f"Image dimensions: {img_w}x{img_h}")
    print()
    print("=== Check FPS ===")
    print(f"Average time taken: {avg_ms:.1f} ms/帧")
    print(f"Check FPS: {fps:.1f}")


if __name__ == "__main__":
    main()
