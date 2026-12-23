"""테스트용 가상 도로: 순환 코스, 라이다/카메라 렌더링, 차량 모델."""
import math

import cv2
import numpy as np

from .geometry import wrap_angle

WIDTH, HEIGHT, RADIUS = 90.0, 60.0, 15.0  # 차선 중앙선(둥근 사각형)의 크기
ROAD_HALF = 5.25   # 도로 반폭 (3.5 m 차로 3개)
LANE_HALF = 1.75   # 가운데 차로 반폭


def signed_distance(x, y):
    """중앙선까지의 부호 있는 거리. 코스 바깥쪽이 양수."""
    qx = np.abs(x) - (WIDTH / 2 - RADIUS)
    qy = np.abs(y) - (HEIGHT / 2 - RADIUS)
    return (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
            + np.minimum(np.maximum(qx, qy), 0) - RADIUS)


def _build_centerline():
    hw, hh, r = WIDTH / 2, HEIGHT / 2, RADIUS
    segments = []
    corners = [(hw - r, -hh + r, -90), (hw - r, hh - r, 0),
               (-hw + r, hh - r, 90), (-hw + r, -hh + r, 180)]
    pts = [(-hw + r, -hh)]
    for cx, cy, a0 in corners:
        a = np.radians(np.linspace(a0, a0 + 90, 200))
        segments.append(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))
    pts = np.vstack([pts] + segments + [pts])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return pts, s


_LINE, _S = _build_centerline()
LENGTH = float(_S[-1])


def on_track(s, lateral=0.0):
    """중앙선을 따라 s(m) 지점의 (x, y, yaw). 반시계 방향으로 달린다."""
    def at(q):
        q = q % LENGTH
        return np.interp(q, _S, _LINE[:, 0]), np.interp(q, _S, _LINE[:, 1])
    (x, y), (x2, y2) = at(s), at(s + 0.1)
    yaw = math.atan2(y2 - y, x2 - x)
    return x - lateral * math.sin(yaw), y + lateral * math.cos(yaw), yaw


def occupancy(resolution=0.5, margin=8.0):
    """(점유 배열, 원점). 도로 밖은 모두 막힌 칸."""
    ox, oy = -WIDTH / 2 - margin, -HEIGHT / 2 - margin
    xs = ox + (np.arange(int((WIDTH + 2 * margin) / resolution)) + 0.5) * resolution
    ys = oy + (np.arange(int((HEIGHT + 2 * margin) / resolution)) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    return np.abs(signed_distance(gx, gy)) > ROAD_HALF, (ox, oy)


def raycast(pose, circles, beams=360, max_range=40.0):
    """2D 라이다. 각 방향의 거리(없으면 inf)를 돌려준다. 첫 빔은 -pi 방향."""
    angles = pose[2] - math.pi + np.arange(beams) * 2 * math.pi / beams
    dx, dy = np.cos(angles), np.sin(angles)
    t = np.zeros(beams)
    for _ in range(80):  # 벽까지의 거리만큼 전진하기를 반복 (sphere tracing)
        gap = ROAD_HALF - np.abs(signed_distance(pose[0] + t * dx, pose[1] + t * dy))
        t = np.minimum(t + np.maximum(gap, 0.0), max_range)
    for cx, cy, r in circles:
        rx, ry = cx - pose[0], cy - pose[1]
        along = rx * dx + ry * dy
        inside = r * r - (rx * rx + ry * ry - along * along)
        hit = (inside > 0) & (along > 0)
        d = along - np.sqrt(np.maximum(inside, 0))
        t = np.where(hit & (d > 0) & (d < t), d, t)
    return np.where(t >= max_range - 1e-6, np.inf, t)


class CameraRenderer:
    """지면 텍스처, 장애물, 신호등을 그려 전방 카메라 이미지를 만든다."""
    TEX_RES = 0.05

    def __init__(self, camera):
        self.cam = camera
        margin = 8.0
        self.ox, self.oy = -WIDTH / 2 - margin, -HEIGHT / 2 - margin
        xs = np.arange(self.ox, -self.ox, self.TEX_RES)
        ys = np.arange(self.oy, -self.oy, self.TEX_RES)
        d = np.abs(signed_distance(*np.meshgrid(xs, ys)))
        self.tex = np.full(d.shape + (3,), (60, 110, 70), np.uint8)
        self.tex[d <= ROAD_HALF] = (75, 75, 75)
        self.tex[np.abs(d - LANE_HALF) < 0.08] = (235, 235, 235)
        # 픽셀마다 지면과 만나는 점(차량 좌표)을 미리 계산한다.
        u, v = np.meshgrid(np.arange(camera.width), np.arange(camera.height))
        a = (u - camera.width / 2.0) / camera.focal
        b = (v - camera.height / 2.0) / camera.focal
        c, s = math.cos(camera.pitch), math.sin(camera.pitch)
        down = s + b * c
        self.ground = down > 0.01
        t = camera.mount_height / np.where(self.ground, down, 1.0)
        self.gx = camera.mount_x + t * (c - b * s)
        self.gy = -t * a

    def render(self, pose, circles, light=None):
        """light = (x, y, yaw, 상태)."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        wx = pose[0] + c * self.gx - s * self.gy
        wy = pose[1] + s * self.gx + c * self.gy
        img = cv2.remap(self.tex, ((wx - self.ox) / self.TEX_RES).astype(np.float32),
                        ((wy - self.oy) / self.TEX_RES).astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(60, 110, 70))
        img[~self.ground] = (200, 170, 140)
        local = []
        for x, y, r in circles:
            dx, dy = x - pose[0], y - pose[1]
            local.append((c * dx + s * dy, -s * dx + c * dy, r))
        for x, y, r in sorted(local, reverse=True):  # 먼 것부터 그린다
            if x - r < self.cam.mount_x + 0.5:
                continue
            u, v, _ = self.cam.project([x - r] * 2, [y + r, y - r], [1.5, 0.0])
            cv2.rectangle(img, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])),
                          (120, 60, 40), -1)
        if light is not None:
            self._draw_light(img, pose, light)
        return img

    def _draw_light(self, img, pose, light):
        lx, ly, lyaw, state = light
        dx, dy = lx - pose[0], ly - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        x, y = c * dx + s * dy, -s * dx + c * dy
        if x < 3.0 or x > 50.0 or abs(wrap_angle(lyaw - pose[2])) > 1.0:
            return
        colors = {'red': (30, 30, 255), 'yellow': (0, 220, 255), 'green': (80, 255, 60)}
        for i, name in enumerate(('red', 'yellow', 'green')):
            u, v, depth = self.cam.project(x, y + 1.0 - i, 4.2)
            r = self.cam.focal * 0.4 / float(depth)
            center = (int(u), int(v))
            k = int(math.ceil(r * 1.25))
            cv2.rectangle(img, (center[0] - k, center[1] - k),
                          (center[0] + k, center[1] + k), (20, 20, 20), -1)
        for i, name in enumerate(('red', 'yellow', 'green')):
            if name == state:
                u, v, depth = self.cam.project(x, y + 1.0 - i, 4.2)
                r = self.cam.focal * 0.4 / float(depth)
                cv2.circle(img, (int(round(float(u) * 16)), int(round(float(v) * 16))),
                           int(round(r * 16)), colors[name], -1, cv2.LINE_AA, 4)


class BicycleModel:
    """운동학적 자전거 모델. 기준점은 뒷바퀴 축 중앙."""

    def __init__(self, x, y, yaw, wheelbase=2.6, max_steer=0.55, max_steer_rate=1.0,
                 max_accel=2.0, max_decel=6.0):
        self.x, self.y, self.yaw = x, y, yaw
        self.v = self.steer = 0.0
        self.wheelbase, self.max_steer = wheelbase, max_steer
        self.max_steer_rate = max_steer_rate
        self.max_accel, self.max_decel = max_accel, max_decel

    @property
    def pose(self):
        return self.x, self.y, self.yaw

    @property
    def yaw_rate(self):
        return self.v * math.tan(self.steer) / self.wheelbase

    def step(self, speed_cmd, steer_cmd, dt):
        dv = max(-self.max_decel * dt, min(self.max_accel * dt, speed_cmd - self.v))
        self.v = max(0.0, self.v + dv)
        target = max(-self.max_steer, min(self.max_steer, steer_cmd))
        ds = self.max_steer_rate * dt
        self.steer += max(-ds, min(ds, target - self.steer))
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.yaw = wrap_angle(self.yaw + self.yaw_rate * dt)
