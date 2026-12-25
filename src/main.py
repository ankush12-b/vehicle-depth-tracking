"""
main.py
Real-time object detection + tracking + metric depth + proximity alerts + BEV map.
"""

import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO

from depth_utils import MetricDepthEstimator
from tracker_utils import TrackHistory
from bev import BEVMap


def get_color(track_id):
    np.random.seed(track_id * 37 % 255)
    return tuple(int(c) for c in np.random.randint(60, 255, 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--encoder", type=str, default="vitl", choices=["vits", "vitb", "vitl"])
    parser.add_argument("--scene", type=str, default="outdoor", choices=["indoor", "outdoor"])
    parser.add_argument("--yolo_model", type=str, default="yolov8n.pt")
    parser.add_argument("--proximity_m", type=float, default=1.5)
    parser.add_argument("--output", type=str, default="output/result.mp4")
    parser.add_argument("--depth_every_n", type=int, default=1)
    args = parser.parse_args()

    max_depth = 20 if args.scene == "indoor" else 80
    source = int(args.source) if args.source.isdigit() else args.source

    print("[INFO] Loading YOLO...")
    yolo = YOLO(args.yolo_model)

    print("[INFO] Loading metric depth model...")
    depth_estimator = MetricDepthEstimator(
        checkpoint_path=args.checkpoint,
        encoder=args.encoder,
        max_depth=max_depth
    )

    track_history = TrackHistory(proximity_threshold_m=args.proximity_m)

    cap = cv2.VideoCapture(source)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    bev = BEVMap(width=400, height=h, max_range_m=max_depth)

    out_w = w + bev.width
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, fps_in, (out_w, h))

    frame_idx = 0
    cached_depth_map = None
    fps_smooth = 0

    print("[INFO] Starting inference loop. Press 'q' to quit.")

    while cap.isOpened():
        t_start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % args.depth_every_n == 0 or cached_depth_map is None:
            cached_depth_map = depth_estimator.infer(frame)
        depth_map = cached_depth_map

        results = yolo.track(frame, persist=True, verbose=False)[0]

        bev_objects = []
        active_ids = []

        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids = results.boxes.id.cpu().numpy().astype(int)
            clss = results.boxes.cls.cpu().numpy().astype(int)
            names = results.names

            for box, track_id, cls_id in zip(boxes, ids, clss):
                active_ids.append(track_id)
                label = names[cls_id]

                obj_depth = depth_estimator.get_object_depth(depth_map, box, method="median")
                track_history.update(track_id, obj_depth)
                approaching = track_history.is_approaching(track_id)
                too_close = track_history.is_too_close(obj_depth)

                color = get_color(track_id)
                if too_close:
                    color = (0, 0, 255)

                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                depth_str = f"{obj_depth:.1f}m" if obj_depth is not None else "N/A"
                arrow = " approaching" if approaching else ""
                text = f"#{track_id} {label} {depth_str}{arrow}"
                cv2.putText(frame, text, (x1, max(y1 - 8, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                if too_close:
                    cv2.putText(frame, "TOO CLOSE!", (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                cx = (x1 + x2) / 2
                x_norm = (cx - w / 2) / (w / 2)
                bev_objects.append({
                    "depth": obj_depth,
                    "x_norm": x_norm,
                    "label": label,
                    "color": color
                })

        track_history.cleanup_stale(active_ids)

        bev_frame = bev.render(bev_objects)

        dt = time.time() - t_start
        fps_now = 1.0 / dt if dt > 0 else 0
        fps_smooth = 0.9 * fps_smooth + 0.1 * fps_now if fps_smooth else fps_now
        cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        combined = np.hstack([frame, bev_frame])
        writer.write(combined)

        cv2.imshow("Detection + Metric Depth + BEV", combined)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Saved output to {args.output}")


if __name__ == "__main__":
    main()
