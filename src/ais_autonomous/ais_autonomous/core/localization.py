"""확장 칼만 필터(EKF): 휠 속도 + IMU + GPS 융합 위치 추정."""
import math

import numpy as np

from .geometry import wrap_angle


class EKF:
    """상태 = [x, y, yaw, 자이로 바이어스]."""

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.x = np.array([x, y, yaw, 0.0])
        self.P = np.diag([1.0, 1.0, 0.1, 0.01])

    @property
    def pose(self):
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    def predict(self, speed, yaw_rate, dt, speed_std=0.2, gyro_std=0.03):
        yaw = self.x[2]
        c, s = math.cos(yaw), math.sin(yaw)
        self.x[0] += speed * c * dt
        self.x[1] += speed * s * dt
        self.x[2] = wrap_angle(yaw + (yaw_rate - self.x[3]) * dt)
        F = np.eye(4)
        F[0, 2], F[1, 2], F[2, 3] = -speed * s * dt, speed * c * dt, -dt
        G = np.array([[c * dt, 0], [s * dt, 0], [0, dt], [0, 0]])
        Q = np.diag([speed_std ** 2, gyro_std ** 2])
        self.P = F @ self.P @ F.T + G @ Q @ G.T
        self.P[3, 3] += 1e-7 * dt

    def update_position(self, x, y, std, gate=25.0):
        """GPS 위치로 보정한다. 터무니없이 튄 값이면 무시하고 False."""
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        S = H @ self.P @ H.T + np.eye(2) * std ** 2
        innovation = np.array([x, y]) - self.x[:2]
        if innovation @ np.linalg.solve(S, innovation) > gate:
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x += K @ innovation
        self.x[2] = wrap_angle(self.x[2])
        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ K.T * std ** 2
        return True
