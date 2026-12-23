"""행동 결정(상태 기계), 앞차 간격 유지(ACC), 긴급 제동(AEB)."""
import math
from dataclasses import dataclass

import numpy as np

from .geometry import arc_lengths, nearest_index, path_yaws


@dataclass
class Lead:
    gap: float    # 앞범퍼부터 장애물까지의 거리(m)
    speed: float  # 경로 방향 속도(m/s)


def find_lead(path, pose, obstacles, front_overhang=3.3, half_width=1.2, horizon=40.0):
    """내 경로 위에 있는 가장 가까운 장애물. obstacles = [(x, y, r, vx, vy), ...]"""
    ahead = path[nearest_index(path, pose):]
    if len(ahead) < 2:
        return None
    s, yaws = arc_lengths(ahead), path_yaws(ahead)
    best = None
    for x, y, r, vx, vy in obstacles:
        d = np.hypot(ahead[:, 0] - x, ahead[:, 1] - y)
        i = int(d.argmin())
        if d[i] > half_width + r or i == 0 or s[i] > horizon:
            continue
        gap = s[i] - front_overhang - r
        if best is None or gap < best.gap:
            best = Lead(float(gap), vx * math.cos(yaws[i]) + vy * math.sin(yaws[i]))
    return best


def passes_close(path, pose, obstacles, half_width=1.2, extra=1.5, horizon=18.0):
    """경로 위는 아니지만 바로 옆을 스쳐 지나갈 장애물이 있는가."""
    ahead = path[nearest_index(path, pose):]
    ahead = ahead[arc_lengths(ahead) <= horizon]
    return any(np.hypot(ahead[:, 0] - x, ahead[:, 1] - y).min() < half_width + r + extra
               for x, y, r, _, _ in obstacles)


def acc_speed(lead, own_speed, cruise, time_gap=1.5, min_gap=3.0, gain=0.4):
    """시간 간격을 일정하게 유지하는 ACC 목표 속도."""
    error = lead.gap - (min_gap + time_gap * own_speed)
    return max(0.0, min(cruise, lead.speed + gain * error))


class BehaviorPlanner:
    """상태: WAIT, CRUISE, FOLLOW, STOP_LIGHT, AVOID, SLOW_PERSON"""

    def __init__(self, cruise_speed=6.0, light_stop_distance=11.0, comfort_decel=1.5,
                 max_decel=3.0, light_memory=1.0, person_speed=2.0, avoid_speed=3.0,
                 time_gap=1.5, min_gap=3.0, acc_gain=0.4):
        self.cruise = cruise_speed
        self.light_stop_distance = light_stop_distance
        self.comfort_decel, self.max_decel = comfort_decel, max_decel
        self.light_memory, self.person_speed = light_memory, person_speed
        self.avoid_speed = avoid_speed
        self.acc = {'time_gap': time_gap, 'min_gap': min_gap, 'gain': acc_gain}
        self._light = ('none', math.inf, -math.inf)
        self._committed = False  # 신호 앞에서 멈추기에 너무 늦어 통과하기로 함
        self._stopping = False

    def _light_speed(self, light, own_speed, dt, now):
        """신호등 때문에 지켜야 하는 속도. 상관없으면 None."""
        state, distance = light
        if state != 'none':
            self._light = (state, distance, now)
        else:
            # 잠깐 못 본 경우에는 마지막 신호를 이동 거리만큼 보정해 기억한다.
            state, distance, seen = self._light
            distance -= own_speed * dt
            self._light = (state, distance, seen)
            if now - seen > self.light_memory:
                state = 'none'
        if state not in ('red', 'yellow'):
            self._committed = self._stopping = False
            return None
        room = distance - self.light_stop_distance
        if not self._stopping and not self._committed:
            needed = own_speed ** 2 / (2.0 * self.max_decel)
            if needed > room + 1.0:
                self._committed = True
            elif own_speed ** 2 / (2.0 * self.comfort_decel) + 5.0 > room:
                self._stopping = True
        if self._committed:
            return None
        if not self._stopping:
            return self.cruise
        return math.sqrt(2.0 * self.comfort_decel * room) if room > 0.3 else 0.0

    def update(self, has_path, own_speed, lead, light, person, dt, now, close=False):
        """(상태 이름, 목표 속도)를 돌려준다."""
        light_speed = self._light_speed(light, own_speed, dt, now)
        if not has_path:
            return 'WAIT', 0.0
        options = [(self.cruise, 'CRUISE')]
        if light_speed is not None and self._stopping:
            options.append((min(self.cruise, light_speed), 'STOP_LIGHT'))
        if lead is not None:
            options.append((acc_speed(lead, own_speed, self.cruise, **self.acc), 'FOLLOW'))
        elif close:
            options.append((min(self.cruise, self.avoid_speed), 'AVOID'))
        if person:
            options.append((min(self.cruise, self.person_speed), 'SLOW_PERSON'))
        speed, state = min(options, key=lambda o: o[0])
        return state, speed


def corridor_distance(points, curvature, half_width=1.1, front=3.3, max_distance=30.0):
    """현재 조향대로 달릴 때 지나갈 통로 안에서 가장 가까운 점까지의 거리(m)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return math.inf
    x, y = points[:, 0], points[:, 1]
    if abs(curvature) < 1e-3:
        travel, lateral = x, y
    else:
        radius = 1.0 / curvature
        # 회전 중심은 (0, radius)
        lateral = radius - np.sign(radius) * np.hypot(x, y - radius)
        angle = np.arctan2(x, np.sign(radius) * (radius - y))
        travel = angle * abs(radius)
    inside = (np.abs(lateral) < half_width) & (travel > front - 0.3) & (travel < max_distance)
    return float(travel[inside].min() - front) if inside.any() else math.inf


class EmergencyBrake:
    """AEB: 멈출 수 있는 거리보다 가까우면 즉시 정지. 안전해질 때까지 유지한다."""

    def __init__(self, decel=5.0, reaction=0.25, margin=1.0, release_time=1.0):
        self.decel, self.reaction = decel, reaction
        self.margin, self.release_time = margin, release_time
        self.active = False
        self._clear_since = None

    def update(self, distance, speed, now):
        stop = speed * self.reaction + speed ** 2 / (2.0 * self.decel) + self.margin
        if distance < stop:
            self.active, self._clear_since = True, None
        elif self.active:
            if self._clear_since is None:
                self._clear_since = now
            if now - self._clear_since >= self.release_time:
                self.active = False
        return self.active
