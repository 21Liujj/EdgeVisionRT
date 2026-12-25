"""Causal TCN over per-frame hand-object features (J05). Training needs labelled sequences.

Every convolution is left-padded only, so output t depends on frames <= t.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from edgevision_perception.interaction import hand_geometry, hand_object_distance

LABELS = ('idle', 'approach', 'grasp', 'move', 'place', 'withdraw')
FEATURES = ('distance', 'object_speed', 'hand_speed', 'comotion', 'touch', 'hand_visible', 'object_visible')


def features(frames, hand_id, track_id):
    """One row per frame; velocities use only the previous frame and timestamps."""
    rows, previous = [], None
    size = 1.0
    for frame in frames:
        hand = next((h for h in frame['hands'] if h['hand_id'] == hand_id), None)
        obj = next((o for o in frame['objects'] if o['track_id'] == track_id), None)
        geometry = hand_geometry(hand, 5) if hand else None
        if geometry:
            size = geometry['size']
        visible = bool(obj and obj.get('visible', True))
        distance = min(hand_object_distance(geometry, obj), 5.0) if geometry and visible else 5.0
        object_speed = hand_speed = comotion = 0.0
        anchor = obj['anchor_px'] if visible else None
        center = geometry['center'] if geometry else None
        if previous:
            dt = frame['t_s'] - previous[0]
            if dt > 0 and anchor and previous[1]:
                ov = ((anchor[0] - previous[1][0]) / size / dt, (anchor[1] - previous[1][1]) / size / dt)
                object_speed = min(math.hypot(*ov), 10.0)
                if center and previous[2]:
                    hv = ((center[0] - previous[2][0]) / size / dt, (center[1] - previous[2][1]) / size / dt)
                    hand_speed = min(math.hypot(*hv), 10.0)
                    norm = math.hypot(*ov) * math.hypot(*hv)
                    comotion = (ov[0] * hv[0] + ov[1] * hv[1]) / norm if norm > 1e-6 else 0.0
        rows.append([distance, object_speed, hand_speed, comotion, float(distance <= 0.15), float(bool(geometry)),
                     float(visible)])
        previous = (frame['t_s'], anchor, center)
    return torch.tensor(rows, dtype=torch.float32)


class CausalBlock(nn.Module):
    def __init__(self, channels, dilation, kernel=3):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)

    def forward(self, x):
        return x + F.relu(self.conv(F.pad(x, (self.pad, 0))))


class CausalTCN(nn.Module):
    def __init__(self, inputs=len(FEATURES), channels=32, classes=len(LABELS), dilations=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(inputs, channels, 1)
        self.blocks = nn.Sequential(*[CausalBlock(channels, d) for d in dilations])
        self.out = nn.Conv1d(channels, classes, 1)
        self.receptive_field = 1 + sum(2 * d for d in dilations)

    def forward(self, x):  # (batch, time, features) -> (batch, time, classes)
        return self.out(self.blocks(self.inp(x.transpose(1, 2)))).transpose(1, 2)
