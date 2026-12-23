"""차량 제어: PID(속도), Pure Pursuit / Stanley(조향), 커브 감속."""
import math

import numpy as np

from .geometry import (arc_lengths, nearest_index, path_curvatures, path_yaws,
                       to_vehicle, wrap_angle)


class PID:
    """적분 누적을 제한하는(anti-windup) 기본 PID."""

    def __init__(self, kp, ki, kd, limit):
        self.kp, self.ki, self.kd, self.limit = kp, ki, kd, limit
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_error = None

    def update(self, error, dt):
        derivative = 0.0
        if self.prev_error is not None and dt > 0:
            derivative = (error - self.prev_error) / dt
        self.prev_error = error
        candidate = self.integral + error * dt
        raw = self.kp * error + self.ki * candidate + self.kd * derivative
        out = max(-self.limit, min(self.limit, raw))
        # 출력이 한계에 걸렸을 때는 적분을 더 쌓지 않는다.
        if out == raw or error * raw < 0:
            self.integral = candidate
        return out


def pure_pursuit(path, pose, speed, wheelbase, min_lookahead=4.0, gain=0.8):
    """전방 목표점을 향해 원호를 그리도록 하는 조향각(rad)."""
    lookahead = max(min_lookahead, gain * speed)
    i = nearest_index(path, pose)
    ahead = path[i:]
    dist = np.hypot(ahead[:, 0] - pose[0], ahead[:, 1] - pose[1])
    far = np.nonzero(dist >= lookahead)[0]
    target = ahead[far[0]] if len(far) else ahead[-1]
    x, y = to_vehicle(target, pose)[0]
    d2 = x * x + y * y
    if d2 < 1e-6:
        return 0.0
    return math.atan(wheelbase * 2.0 * y / d2)


def stanley(path, pose, speed, wheelbase, k=1.0, softening=1.0):
    """앞바퀴 기준 방향 오차 + 횡방향 오차를 줄이는 조향각(rad)."""
    front = (pose[0] + wheelbase * math.cos(pose[2]),
             pose[1] + wheelbase * math.sin(pose[2]))
    i = nearest_index(path, front)
    yaw = path_yaws(path)[i]
    dx, dy = front[0] - path[i, 0], front[1] - path[i, 1]
    # 경로의 왼쪽에 있으면 양수
    cross_track = -math.sin(yaw) * dx + math.cos(yaw) * dy
    return wrap_angle(yaw - pose[2]) - math.atan2(k * cross_track, softening + speed)


def path_speed_limit(path, pose, max_speed, lat_accel=1.5, decel=1.2, horizon=25.0,
                     goal_tolerance=0.5):
    """앞쪽 커브와 경로 끝을 고려한 최고 속도(m/s)."""
    i = nearest_index(path, pose)
    ahead = path[i:]
    if len(ahead) < 2:
        return 0.0
    s = arc_lengths(ahead)
    # 짧은 구간의 꺾임에 과민하지 않도록 곡률을 평균낸다.
    kappa = np.abs(np.convolve(np.pad(path_curvatures(ahead), 2, mode='edge'),
                               np.ones(5) / 5.0, mode='valid'))
    near = s <= horizon
    curve = np.sqrt(lat_accel / np.maximum(kappa[near], 1e-3))
    # 커브에 도착할 때까지 감속하면 되므로 거리만큼 여유를 준다.
    limit = float(np.min(np.sqrt(curve ** 2 + 2.0 * decel * s[near])))
    remaining = max(0.0, s[-1] - goal_tolerance)
    return min(max_speed, limit, math.sqrt(2.0 * decel * remaining))
