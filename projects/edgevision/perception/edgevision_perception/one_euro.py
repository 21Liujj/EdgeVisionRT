"""One Euro filter (Casiez et al., CHI 2012) over timestamped point arrays.

Causal: each output uses only past samples. Time comes from the capture
timestamp, never from frame counts. A gap longer than max_gap_s or an invalid
point resets that point, so stale state is not reused after occlusion.
"""
import math

import numpy as np


def _alpha(cutoff, dt):
    return 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)


class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0, max_gap_s=0.5):
        if min_cutoff <= 0 or beta < 0 or d_cutoff <= 0 or max_gap_s <= 0:
            raise ValueError('INVALID_FILTER_PARAMETERS')
        self.min_cutoff, self.beta, self.d_cutoff, self.max_gap_s = min_cutoff, beta, d_cutoff, max_gap_s
        self.value = self.derivative = self.time = self.seen = None

    def __call__(self, t_s, points, valid=None):
        points = np.asarray(points, np.float64)
        valid = np.ones(len(points), bool) if valid is None else np.asarray(valid, bool)
        if self.value is None or points.shape != self.value.shape:
            self.value, self.derivative = points.copy(), np.zeros_like(points)
            self.seen = valid.copy()
            self.time = np.where(valid, t_s, -np.inf)
            return points.copy()
        output = points.copy()
        for i in np.flatnonzero(valid):
            dt = t_s - self.time[i]
            if self.seen[i] and dt <= 0:
                raise ValueError('NON_MONOTONIC_TIMESTAMP')
            if not self.seen[i] or dt > self.max_gap_s:
                self.value[i], self.derivative[i] = points[i], 0
            else:
                raw_derivative = (points[i] - self.value[i]) / dt
                a_d = _alpha(self.d_cutoff, dt)
                self.derivative[i] = a_d * raw_derivative + (1 - a_d) * self.derivative[i]
                cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.derivative[i])
                a = _alpha(cutoff, dt)
                self.value[i] = a * points[i] + (1 - a) * self.value[i]
            self.time[i], self.seen[i] = t_s, True
            output[i] = self.value[i]
        return output
