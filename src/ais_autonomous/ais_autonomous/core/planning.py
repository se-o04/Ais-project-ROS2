"""경로 계획: 점유 격자 지도 위에서 A*를 돌리고 경로를 부드럽게 만든다."""
import heapq
import math

import cv2
import numpy as np

from .geometry import resample


class GridMap:
    """점유 격자 지도. occupied[row, col], row는 y축, col은 x축 방향."""

    def __init__(self, occupied, resolution, origin):
        self.occupied = np.asarray(occupied, dtype=bool)
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self._distance = None

    @property
    def distance(self):
        """각 칸에서 가장 가까운 장애물까지의 거리(m)."""
        if self._distance is None:
            if self.occupied.any():
                free = (~self.occupied).astype(np.uint8)
                self._distance = cv2.distanceTransform(
                    free, cv2.DIST_L2, 5) * self.resolution
            else:
                self._distance = np.full(self.occupied.shape, 1e3, np.float32)
        return self._distance

    def cells(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        col = np.floor((points[:, 0] - self.origin[0]) / self.resolution).astype(int)
        row = np.floor((points[:, 1] - self.origin[1]) / self.resolution).astype(int)
        return row, col

    def distance_at(self, points):
        """점마다 장애물까지의 거리. 지도 밖은 0."""
        row, col = self.cells(points)
        h, w = self.occupied.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        out = np.zeros(len(row))
        out[inside] = self.distance[row[inside], col[inside]]
        return out

    def center(self, row, col):
        return (self.origin[0] + (col + 0.5) * self.resolution,
                self.origin[1] + (row + 0.5) * self.resolution)

    def with_obstacles(self, circles):
        """원형 장애물 (x, y, 반지름)을 추가한 새 지도."""
        if len(circles) == 0:
            return self
        h, w = self.occupied.shape
        ys, xs = np.mgrid[0:h, 0:w]
        cx, cy = self.center(ys, xs)
        occ = self.occupied.copy()
        for x, y, r in circles:
            occ |= (cx - x) ** 2 + (cy - y) ** 2 <= r * r
        return GridMap(occ, self.resolution, self.origin)


def _nearest_free(blocked, row, col, max_cells):
    """출발/도착 칸이 막혀 있으면 가까운 빈 칸을 찾는다."""
    h, w = blocked.shape
    if 0 <= row < h and 0 <= col < w and not blocked[row, col]:
        return row, col
    r0, r1 = max(0, row - max_cells), min(h, row + max_cells + 1)
    c0, c1 = max(0, col - max_cells), min(w, col + max_cells + 1)
    if r0 >= r1 or c0 >= c1:
        return None
    free = np.argwhere(~blocked[r0:r1, c0:c1])
    if len(free) == 0:
        return None
    free += (r0, c0)
    return tuple(free[np.argmin(((free - (row, col)) ** 2).sum(axis=1))])


def astar(grid, start, goal, clearance=1.3, comfort=5.5, weight=8.0):
    """A* 최단 경로. 벽에 가까울수록 비용을 높여 길 가운데로 달리게 한다.

    찾지 못하면 None, 찾으면 (N, 2) 좌표 배열을 돌려준다.
    """
    dist = grid.distance
    blocked = dist < clearance
    reach = int(math.ceil(2.0 / grid.resolution))
    (sr, gr), (sc, gc) = grid.cells([start, goal])
    s = _nearest_free(blocked, sr, sc, reach)
    g = _nearest_free(blocked, gr, gc, reach)
    if s is None or g is None:
        return None
    s, g = (int(s[0]), int(s[1])), (int(g[0]), int(g[1]))
    h, w = blocked.shape
    penalty = 1.0 + weight * np.clip(1.0 - dist / comfort, 0.0, 1.0) ** 2
    blocked_l, penalty_l = blocked.tolist(), penalty.tolist()
    moves = [(dr, dc, math.hypot(dr, dc))
             for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    cost, parent, closed = {s: 0.0}, {}, set()
    queue = [(math.dist(s, g), s)]
    while queue:
        _, node = heapq.heappop(queue)
        if node in closed:
            continue
        if node == g:
            cells = [node]
            while node in parent:
                node = parent[node]
                cells.append(node)
            return np.array([grid.center(r, c) for r, c in reversed(cells)])
        closed.add(node)
        r, c = node
        for dr, dc, step in moves:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or blocked_l[nr][nc]:
                continue
            new = cost[node] + step * penalty_l[nr][nc]
            if new < cost.get((nr, nc), math.inf):
                cost[(nr, nc)] = new
                parent[(nr, nc)] = node
                heapq.heappush(queue, (new + math.dist((nr, nc), g), (nr, nc)))
    return None


def smooth_path(path, grid, clearance=1.3, step=0.5, iterations=80):
    """양 끝은 고정하고 꺾인 부분을 편다. 장애물에 너무 붙는 점은 움직이지 않는다."""
    path = resample(path, step)
    if len(path) < 3:
        return path
    original = path.copy()
    for _ in range(iterations):
        new = path.copy()
        new[1:-1] += (0.05 * (original[1:-1] - path[1:-1])
                      + 0.45 * (path[:-2] + path[2:] - 2.0 * path[1:-1]))
        bad = grid.distance_at(new) < clearance
        new[bad] = path[bad]
        path = new
    return resample(path, step)
