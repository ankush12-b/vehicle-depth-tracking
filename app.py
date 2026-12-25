"""
app.py
Gradio web UI: upload a video, choose scene type, get back annotated output.
"""

import gradio as gr
import cv2
import numpy as np
import os
from ultralytics import YOLO

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from depth_utils import MetricDepthEstimator
from tracker_utils import TrackHistory
from bev import BEVMap

CHECKPOINTS = {
    "outdoor": "Depth-Anything-V2/checkpoints/depth_anything_v2_metric_vkitti_vitl.pth",
    "indoor": "Depth-Anything-V2/checkpoints/depth_anything_v2_metric_hypersim_vitl.pth",
}

yolo_model = None
depth_models = {}


def get_yolo():
    global yolo_model
    if yolo_model is None:
        yolo_model = YOLO("yolov8n.pt")
    return yolo_model


def get_depth_model(scene):
    global depth_models
    if scene not in depth_models:
        max_depth = 20 if scene == "indoor" else 80
        depth_models[scene] = MetricDepthEstimator(
            checkpoint_path=CHECKPOINTS[scene],
            encoder="vitl",
            max_depth=max_depth
        )
    return depth_models[scene]


def get_color(track_id):
    np.random.seed(track_id * 37 % 255)
    return tuple(int(c) for c in np.random.randint(60, 255, 3))


def process_video(video_path, scene, proximity_m, progress=gr.Progress()):
    yolo = get_yolo()
    depth_estimator = get_depth_model(scene)
    max_depth = 20 if scene == "indoor" else 80

    track_history = TrackHistory(proximity_threshold_m=proximity_m)
    bev = BEVMap(max_range_m=max_depth)

    cap = cv2.VideoCapture(video_path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = "output/gradio_result.mp4"
    os.makedirs("output", exist_ok=True)
    out_w = w + bev.width
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps_in, (out_w, h))

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        depth_map = depth_estimator.infer(frame)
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
                cv2.putText(frame, f"#{track_id} {label} {depth_str}{arrow}",
                            (x1, max(y1 - 8, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                cx = (x1 + x2) / 2
                x_norm = (cx - w / 2) / (w / 2)
                bev_objects.append({"depth": obj_depth, "x_norm": x_norm, "label": label, "color": color})

        track_history.cleanup_stale(active_ids)
        bev_frame = bev.render(bev_objects)
        combined = np.hstack([frame, bev_frame])
        writer.write(combined)

        frame_idx += 1
        if total_frames > 0:
            progress(frame_idx / total_frames, desc=f"Processing frame {frame_idx}/{total_frames}")

    cap.release()
    writer.release()
    return out_path


with gr.Blocks(title="Metric Depth + Object Detection") as demo:
    gr.Markdown("# Real-Time Object Detection with Metric Depth Estimation")
    gr.Markdown("Upload a video. Get back object tracking, real-world distances (meters), proximity alerts, and a bird's-eye-view map.")

    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Upload Video")
            scene_input = gr.Radio(["outdoor", "indoor"], value="outdoor", label="Scene Type")
            proximity_input = gr.Slider(0.5, 5.0, value=1.5, step=0.1, label="Proximity Alert Threshold (m)")
            run_btn = gr.Button("Run Pipeline", variant="primary")
        with gr.Column():
            video_output = gr.Video(label="Result")

    run_btn.click(fn=process_video, inputs=[video_input, scene_input, proximity_input], outputs=video_output)

if __name__ == "__main__":
    demo.launch()
