# Vehicle detection and distance from a single camera

Detects and tracks vehicles in road video, estimates how far away each one is in metres, and plots them on a bird's-eye-view map. It uses one ordinary camera, with no LiDAR or stereo.

![Demo: tracked vehicles with distances, and the bird's-eye-view map](docs/demo.gif)

## How it works

```mermaid
flowchart LR
    V[Video frame] --> Y[YOLOv8n<br/>detect and track]
    V --> D[Depth Anything V2<br/>metric depth map]
    Y --> M[Median depth<br/>inside each box]
    D --> M
    M --> H[Distance history<br/>per track ID]
    H --> A[Approaching and<br/>too-close flags]
    M --> B[Bird's-eye-view map]
```

1. **Detection and tracking:** YOLOv8n finds objects and gives each one an ID that carries across frames.
2. **Depth:** Depth Anything V2 (metric version) predicts a distance in metres for every pixel.
3. **Distance per object:** the median depth inside the box. The median is less affected than the mean by background pixels at the box edges.
4. **Motion:** the last 15 distances for each ID give a closing speed. An object is marked "approaching" when its distance falls faster than 0.1 m/s.
5. **Bird's-eye view:** distance sets the radius, and horizontal position in the frame sets the angle, assuming a 90° field of view.

| File | Purpose |
|---|---|
| `src/main.py` | Main loop: reads video, runs both models, draws and saves the result |
| `src/depth_utils.py` | Loads the depth model and gets the distance for a box |
| `src/tracker_utils.py` | Distance history, closing speed and alerts |
| `src/bev.py` | Draws the bird's-eye-view map |
| `app.py` | Gradio web page for uploading a video |

## Setup

Needs Python 3.11 and Git. Developed on an Apple Silicon Mac.

```bash
./setup.sh
source venv/bin/activate
```

This installs the packages, fetches the Depth Anything V2 code and downloads the Small outdoor weights (about 95 MB).

## Run

```bash
python src/main.py --source path/to/video.mp4 --encoder vits \
  --checkpoint Depth-Anything-V2/checkpoints/depth_anything_v2_metric_vkitti_vits.pth \
  --output output/result.mp4
```

Use `--source 0` for a webcam, and press `q` to stop.

| Option | Default | Meaning |
|---|---|---|
| `--encoder` | `vitl` | Depth model size: `vits`, `vitb` or `vitl`. Must match the checkpoint |
| `--scene` | `outdoor` | `outdoor` (up to 80 m) or `indoor` (up to 20 m, needs the Hypersim weights) |
| `--proximity_m` | `1.5` | Distance in metres that triggers the "too close" alert |
| `--depth_every_n` | `1` | Run the depth model every N frames. Higher is faster but less current |

The web page (`python app.py`) currently needs the **Large** weights, which `setup.sh` does not download.

## Known limitations

- **Distances are not validated.** They have not been compared with measured ground truth, so treat them as estimates.
- **Closing speed uses processing time, not video time.** On recorded video, the speed therefore depends on how fast the computer runs.
- **The bird's-eye view is approximate.** It assumes a 90° field of view and does not use camera calibration.
- **Vehicle classes can be wrong.** YOLOv8n is used pretrained, and it sometimes confuses minivans, pickups and trucks.

## Credits

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Small model Apache-2.0; Base and Large models CC-BY-NC-4.0)

Both models are used pretrained. This repository contains the pipeline that combines them.
