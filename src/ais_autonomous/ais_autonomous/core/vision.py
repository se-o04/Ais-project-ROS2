"""카메라 인지: 차선 인식과 신호등 인식 (OpenCV)."""
import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraModel:
    """핀홀 카메라. 실제 차량에서는 캘리브레이션 값으로 바꿔야 한다."""
    width: int = 480
    height: int = 360
    focal: float = 375.0      # 초점거리(픽셀)
    mount_height: float = 1.5  # 지면에서의 높이(m)
    mount_x: float = 1.5       # 차량 기준점(뒷바퀴 축)에서 앞으로 떨어진 거리(m)
    pitch: float = math.radians(5.0)  # 아래로 숙인 각도

    def project(self, x, y, z):
        """차량 좌표(앞 x, 왼쪽 y, 위 z)를 (u, v, 깊이)로 투영한다."""
        fx = np.asarray(x, dtype=float) - self.mount_x
        up = np.asarray(z, dtype=float) - self.mount_height
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        depth = fx * c - up * s
        safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        u = self.width / 2.0 - self.focal * np.asarray(y, dtype=float) / safe
        v = self.height / 2.0 + self.focal * (-fx * s - up * c) / safe
        return u, v, depth


@dataclass
class Lane:
    coeffs: np.ndarray  # 차선 중앙 y = a x^2 + b x + c (차량 좌표계)
    x_max: float

    @property
    def offset(self):
        """차선 중앙이 차량의 왼쪽에 있으면 양수(m)."""
        return float(self.coeffs[2])

    def path(self, step=0.5):
        x = np.arange(0.0, self.x_max, step)
        return np.column_stack([x, np.polyval(self.coeffs, x)])


class LaneDetector:
    """버드아이뷰 변환 -> 흰색 추출 -> 슬라이딩 윈도우 -> 2차 곡선 맞춤."""

    def __init__(self, camera, lane_width=3.5, white_threshold=170,
                 x_range=(4.5, 18.0), y_half=4.5, resolution=0.05):
        self.lane_width, self.white_threshold = lane_width, white_threshold
        self.x_range, self.y_half, self.res = x_range, y_half, resolution
        # 버드아이뷰: 위쪽 행이 먼 곳, 왼쪽 열이 차량의 왼쪽
        self.xs = np.arange(x_range[1], x_range[0], -resolution)
        self.ys = np.arange(y_half, -y_half, -resolution)
        gx, gy = np.meshgrid(self.xs, self.ys, indexing='ij')
        u, v, _ = camera.project(gx, gy, 0.0)
        self.map_u, self.map_v = u.astype(np.float32), v.astype(np.float32)
        self.coeffs = None

    def _track_line(self, mask, col, windows=9, margin=0.6):
        """시작 열에서 위로 올라가며 차선 픽셀을 모은다."""
        rows, cols = [], []
        size, half = mask.shape[0] // windows, int(margin / self.res)
        shift = 0.0
        for i in range(windows):
            bottom = mask.shape[0] - i * size
            left = max(0, int(col) - half)
            r, c = np.nonzero(mask[bottom - size:bottom, left:int(col) + half])
            if len(c) >= 5:
                new = left + float(c.mean())
                if rows:
                    shift = 0.5 * shift + 0.5 * (new - col + shift)
                rows.append(r + bottom - size)
                cols.append(c + left)
                col = new
            col = min(max(col + shift, 0), mask.shape[1] - 1)
        if len(rows) < 3:
            return None
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        x_end = float(self.xs[rows].max())
        return np.polyfit(self.xs[rows], self.ys[cols], 2), x_end

    def _shift(self, line, side):
        """차선을 법선 방향으로 차로 폭의 절반만큼 옮겨 차로 중앙선을 만든다.

        y로만 옮기면 급커브에서 중앙이 어긋난다.
        """
        coeffs, x_end = line
        x = np.linspace(self.x_range[0], x_end, 40)
        slope = np.polyval(np.polyder(coeffs), x)
        norm = np.hypot(1.0, slope)
        half = side * self.lane_width / 2.0
        cx = x + half * slope / norm
        cy = np.polyval(coeffs, x) - half / norm
        return np.polyfit(cx, cy, 2), float(cx.max())

    def detect(self, bgr):
        """(Lane 또는 None, 디버그 이미지)를 돌려준다."""
        bev = cv2.remap(bgr, self.map_u, self.map_v, cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, self.white_threshold), (180, 60, 255))

        # 가까운 쪽 1/3에서 왼쪽/오른쪽 차선의 시작 위치를 찾는다.
        hist = (mask[-mask.shape[0] // 3:] > 0).sum(axis=0)
        expected = 0.0 if self.coeffs is None else float(np.polyval(self.coeffs, 6.0))
        lines = []
        for side in (1.0, -1.0):
            y0 = expected + side * self.lane_width / 2.0
            near = np.abs(self.ys - y0) < self.lane_width * 0.4
            score = np.where(near, hist, 0)
            lines.append(self._track_line(mask, int(score.argmax()))
                         if score.max() >= 8 else None)

        centers = [self._shift(line, side)
                   for line, side in zip(lines, (1.0, -1.0)) if line is not None]
        if not centers:
            self.coeffs = None
            return None, bev
        if len(centers) == 2:
            gap = abs(np.polyval(centers[0][0] - centers[1][0], 8.0))
            if gap > 0.7:
                # 두 차선이 가리키는 중앙이 다르면 이전 결과와 비슷한 쪽만 믿는다.
                ref = np.zeros(3) if self.coeffs is None else self.coeffs
                centers = [min(centers,
                               key=lambda c: abs(np.polyval(c[0] - ref, 8.0)))]
        center = np.mean([c[0] for c in centers], axis=0)
        x_max = min(max(c[1] for c in centers), self.x_range[1])

        self.coeffs = center if self.coeffs is None else 0.5 * self.coeffs + 0.5 * center
        cols = (self.y_half - np.polyval(self.coeffs, self.xs)) / self.res
        pts = np.column_stack([cols, np.arange(len(self.xs))]).astype(np.int32)
        cv2.polylines(bev, [pts], False, (0, 255, 255), 2)
        return Lane(self.coeffs.copy(), x_max), bev


# HSV 색 범위 (빨강은 색상환의 양 끝에 걸쳐 있다)
_LIGHT_RANGES = {
    'red': [((0, 120, 160), (8, 255, 255)), ((172, 120, 160), (180, 255, 255))],
    'yellow': [((18, 120, 160), (35, 255, 255))],
    'green': [((45, 120, 160), (90, 255, 255))],
}


def detect_traffic_light(bgr, focal, lamp_radius=0.4, min_area=8.0):
    """(상태, 거리 m)를 돌려준다. 없으면 ('none', inf).

    이미지 위쪽 60%에서 동그랗고 밝은 점을 찾고, 램프의 실제 크기로 거리를 추정한다.
    """
    roi = bgr[:int(bgr.shape[0] * 0.6)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    best = ('none', math.inf, 0.0)
    for name, ranges in _LIGHT_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, lo, hi)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            _, _, w, h, area = stats[i]
            if area < min_area or not 0.6 < w / h < 1.6 or area / (w * h) < 0.6:
                continue
            if area > best[2]:
                radius_px = math.sqrt(area / math.pi)
                best = (name, focal * lamp_radius / radius_px, float(area))
    return best[0], best[1]
