"""라이다 인지: 스캔 -> 점군 -> 군집화 -> 추적(위치, 속도)."""
import math
from dataclasses import dataclass, field

import numpy as np


def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max,
                   lidar_x=0.0):
    """LaserScan을 차량 좌표계의 점 (N,2)로 바꾼다."""
    ranges = np.asarray(ranges, dtype=float)
    angles = angle_min + np.arange(len(ranges)) * angle_increment
    ok = np.isfinite(ranges) & (ranges > range_min) & (ranges < range_max)
    r, a = ranges[ok], angles[ok]
    return np.column_stack([lidar_x + r * np.cos(a), r * np.sin(a)])


def cluster(points, gap=0.9, min_points=3):
    """각도 순서로 정렬된 점을 거리 간격으로 묶어 (x, y, 반지름) 목록을 만든다."""
    if len(points) == 0:
        return []
    jumps = np.hypot(*np.diff(points, axis=0).T) > gap
    groups = np.split(points, np.nonzero(jumps)[0] + 1)
    # 스캔의 처음과 끝은 이어져 있다.
    if len(groups) > 1 and math.dist(groups[0][0], groups[-1][-1]) <= gap:
        groups[0] = np.vstack([groups.pop(), groups[0]])
    out = []
    for g in groups:
        if len(g) < min_points:
            continue
        center = (g.min(axis=0) + g.max(axis=0)) / 2.0
        radius = float(np.hypot(*(g - center).T).max())
        out.append((float(center[0]), float(center[1]), max(0.3, radius)))
    return out


@dataclass
class Track:
    x: float
    y: float
    radius: float
    stamp: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    id: int = field(default=0)

    @property
    def speed(self):
        return math.hypot(self.vx, self.vy)


class Tracker:
    """알파-베타 필터로 장애물의 속도를 추정한다."""

    def __init__(self, gate=2.0, alpha=0.5, beta=0.15, timeout=0.6, min_hits=3):
        self.gate, self.alpha, self.beta = gate, alpha, beta
        self.timeout, self.min_hits = timeout, min_hits
        self.tracks = []
        self._next_id = 1

    def update(self, detections, stamp):
        free = set(range(len(detections)))
        # 오래 추적한 물체부터 가장 가까운 검출과 짝을 짓는다.
        for t in sorted(self.tracks, key=lambda t: -t.hits):
            dt = max(1e-3, stamp - t.stamp)
            px, py = t.x + t.vx * dt, t.y + t.vy * dt
            best = min(free, default=None, key=lambda i: math.hypot(
                detections[i][0] - px, detections[i][1] - py))
            if best is None:
                continue
            x, y, r = detections[best]
            if math.hypot(x - px, y - py) > self.gate:
                continue
            free.remove(best)
            t.vx += self.beta * (x - px) / dt
            t.vy += self.beta * (y - py) / dt
            t.x, t.y = px + self.alpha * (x - px), py + self.alpha * (y - py)
            t.radius += 0.3 * (r - t.radius)
            t.stamp, t.hits = stamp, t.hits + 1
        for i in free:
            x, y, r = detections[i]
            self.tracks.append(Track(x, y, r, stamp, id=self._next_id))
            self._next_id += 1
        self.tracks = [t for t in self.tracks if stamp - t.stamp <= self.timeout]
        return [t for t in self.tracks if t.hits >= self.min_hits]
