"""Rotated / mirrored ROI between source pixels and a model crop, with exact inverse.

Continuous pixel coordinates as used by cv2.warpAffine. angle_deg rotates the
ROI counter-clockwise on screen (same sign as cv2.getRotationMatrix2D);
mirroring flips the crop horizontally after rotation. The ROI centre always
maps to the crop centre (W/2, H/2).
"""
import dataclasses
import math

import cv2
import numpy as np


@dataclasses.dataclass(frozen=True)
class Roi:
    cx: float
    cy: float
    width: float
    height: float
    out_w: int
    out_h: int
    angle_deg: float = 0.0
    mirror: bool = False

    def __post_init__(self):
        values = (self.cx, self.cy, self.width, self.height, self.angle_deg)
        if not all(math.isfinite(v) for v in values) or self.width <= 0 or self.height <= 0 \
                or self.out_w <= 0 or self.out_h <= 0:
            raise ValueError('INVALID_ROI')

    @classmethod
    def from_box(cls, box, out_w, out_h, padding=1.25, angle_deg=0.0, mirror=False):
        """Box [x1,y1,x2,y2] padded and aspect-fixed to the output (mmpose top-down convention)."""
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            raise ValueError('EMPTY_BOX')
        w, h = x2 - x1, y2 - y1
        aspect = out_w / out_h
        if w > aspect * h:
            h = w / aspect
        else:
            w = h * aspect
        return cls((x1 + x2) / 2, (y1 + y2) / 2, w * padding, h * padding, out_w, out_h, angle_deg, mirror)

    def matrix(self):
        theta = math.radians(self.angle_deg)
        c, s = math.cos(theta), math.sin(theta)
        # Screen CCW rotation with y pointing down (cv2.getRotationMatrix2D sign).
        rotate = np.array([[c, s], [-s, c]])
        scale = np.diag([self.out_w / self.width, self.out_h / self.height])
        linear = scale @ rotate
        if self.mirror:
            linear = np.diag([-1.0, 1.0]) @ linear
        offset = np.array([self.out_w / 2, self.out_h / 2]) - linear @ np.array([self.cx, self.cy])
        return np.hstack([linear, offset[:, None]])

    def inverse_matrix(self):
        return cv2.invertAffineTransform(self.matrix())

    def crop(self, image):
        return cv2.warpAffine(image, self.matrix(), (self.out_w, self.out_h), flags=cv2.INTER_LINEAR)

    def to_crop(self, points):
        return _apply(self.matrix(), points)

    def to_source(self, points):
        return _apply(self.inverse_matrix(), points)

    def record(self):
        return {**dataclasses.asdict(self), 'source_to_crop': self.matrix().tolist()}


def _apply(matrix, points):
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    return pts @ matrix[:, :2].T + matrix[:, 2]


def upright_angle(wrist, middle_mcp):
    """ROI angle that makes wrist->middle-MCP point up in the crop."""
    dx, dy = middle_mcp[0] - wrist[0], middle_mcp[1] - wrist[1]
    return math.degrees(math.atan2(dx, -dy))
