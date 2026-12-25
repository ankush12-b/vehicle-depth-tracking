"""
depth_utils.py
Wraps Depth Anything V2 (metric) for per-frame metric depth inference.
"""

import torch
import numpy as np
import sys
import os
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPTH_REPO_PATH = os.path.join(PROJECT_ROOT, "Depth-Anything-V2", "metric_depth")
sys.path.append(DEPTH_REPO_PATH)

from depth_anything_v2.dpt import DepthAnythingV2


class MetricDepthEstimator:
    def __init__(self, checkpoint_path, encoder="vitl", max_depth=20, device=None):
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else \
                     "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        model_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        }

        cfg = model_configs[encoder]
        self.model = DepthAnythingV2(**{**cfg, "max_depth": max_depth})
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device).eval()
        print(f"[MetricDepthEstimator] Loaded on device: {self.device}")

    @torch.no_grad()
    def infer(self, frame_bgr):
        return self.model.infer_image(frame_bgr)

    def get_object_depth(self, depth_map, box_xyxy, method="median"):
        x1, y1, x2, y2 = [int(v) for v in box_xyxy]
        h, w = depth_map.shape
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        region = depth_map[y1:y2, x1:x2]
        if method == "center":
            cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
            return float(depth_map[cy, cx])
        return float(np.median(region))
