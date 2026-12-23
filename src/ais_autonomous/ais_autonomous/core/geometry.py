"""여러 모듈이 함께 쓰는 좌표/경로 계산 함수."""
import math

import numpy as np


def wrap_angle(a):
    """각도를 -pi ~ pi 범위로 정리한다."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def to_map(points, pose):
    """차량 좌표계의 점 (N,2)를 지도 좌표계로 변환한다. pose = (x, y, yaw)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return points @ np.array([[c, s], [-s, c]]) + np.array(pose[:2])


def to_vehicle(points, pose):
    """지도 좌표계의 점 (N,2)를 차량 좌표계(앞 x, 왼쪽 y)로 변환한다."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return (points - np.array(pose[:2])) @ np.array([[c, -s], [s, c]])


def arc_lengths(path):
    """경로 시작점부터 각 점까지의 누적 거리."""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])


def resample(path, step):
    """경로를 일정한 간격(step, m)의 점으로 다시 나눈다."""
    path = np.asarray(path, dtype=float)
    s = arc_lengths(path)
    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    path, s = path[keep], s[keep]
    if len(path) < 2:
        return path
    grid = np.linspace(0.0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    return np.column_stack([np.interp(grid, s, path[:, 0]),
                            np.interp(grid, s, path[:, 1])])


def path_yaws(path):
    """경로 각 점에서의 진행 방향."""
    g = np.gradient(path, axis=0)
    return np.arctan2(g[:, 1], g[:, 0])


def path_curvatures(path):
    """경로 각 점의 곡률(1/m). 왼쪽으로 굽으면 양수."""
    if len(path) < 3:
        return np.zeros(len(path))
    yaw = np.unwrap(path_yaws(path))
    s = arc_lengths(path)
    return np.gradient(yaw, s)


def nearest_index(path, point):
    return int(np.argmin(np.hypot(path[:, 0] - point[0], path[:, 1] - point[1])))
