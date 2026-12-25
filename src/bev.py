"""
bev.py
Generates a top-down bird's-eye-view map from object depth + horizontal position.
"""

import numpy as np
import cv2


class BEVMap:
    def __init__(self, width=400, height=400, max_range_m=20, fov_deg=90):
        self.width = width
        self.height = height
        self.max_range_m = max_range_m
        self.fov_deg = fov_deg

    def render(self, objects):
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = (20, 20, 20)
        origin = (self.width // 2, self.height - 10)
        for r_m in range(5, self.max_range_m + 1, 5):
            r_px = int((r_m / self.max_range_m) * (self.height - 20))
            cv2.circle(canvas, origin, r_px, (60, 60, 60), 1)
            cv2.putText(canvas, f"{r_m}m", (origin[0] + 5, origin[1] - r_px),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
        half_fov = np.radians(self.fov_deg / 2)
        length = self.height - 20
        left_pt = (int(origin[0] - length * np.sin(half_fov)), int(origin[1] - length * np.cos(half_fov)))
        right_pt = (int(origin[0] + length * np.sin(half_fov)), int(origin[1] - length * np.cos(half_fov)))
        cv2.line(canvas, origin, left_pt, (50, 50, 50), 1)
        cv2.line(canvas, origin, right_pt, (50, 50, 50), 1)
        for obj in objects:
            depth = obj["depth"]
            x_norm = obj["x_norm"]
            label = obj.get("label", "")
            color = obj.get("color", (0, 255, 0))
            if depth is None or depth <= 0:
                continue
            depth_clamped = min(depth, self.max_range_m)
            r_px = (depth_clamped / self.max_range_m) * (self.height - 20)
            angle = x_norm * half_fov
            px = int(origin[0] + r_px * np.sin(angle))
            py = int(origin[1] - r_px * np.cos(angle))
            cv2.circle(canvas, (px, py), 5, color, -1)
            cv2.putText(canvas, f"{label} {depth:.1f}m", (px + 6, py),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        cv2.circle(canvas, origin, 4, (0, 200, 255), -1)
        return canvas
