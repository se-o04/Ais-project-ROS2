"""경로 계획 -> plan (map 좌표계).

drive_mode=path: 지도에서 A*로 경유지(route)를 순환. RViz의 2D Goal Pose를 받으면 그곳으로 간다.
drive_mode=lane: 카메라가 찾은 차로 중앙을 그대로 따라간다.
"""
import math

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

from ..core.geometry import arc_lengths, nearest_index, path_yaws, to_map
from ..core.planning import astar, smooth_path
from .common import (LATCHED, declare, msg_to_path, odom_to_pose, path_to_msg, run,
                     seconds)
from .obstacle_node import grid_from_msg


class Planner(Node):
    def __init__(self):
        super().__init__('planner')
        self.p = declare(self, drive_mode='path', route=[0.0], clearance=1.3,
                         renew_distance=20.0, keep_distance=5.0, static_speed=0.7, static_hits=10,
                         waypoint_ahead=5.0,
                         wall_comfort=5.5, wall_weight=8.0, smooth_step=0.5,
                         smooth_iterations=80)
        if self.p['drive_mode'] not in ('path', 'lane'):
            raise ValueError('drive_mode는 path 또는 lane이어야 합니다.')
        route = list(self.p['route'])
        self.route = np.array(route).reshape(-1, 2) if len(route) >= 4 else None
        self.next_wp, self.goal = None, None
        self.grid = self.pose = self.path = None
        self.statics = []
        self.create_subscription(OccupancyGrid, 'map', self.on_map, LATCHED)
        self.create_subscription(Odometry, 'localization/odom', self.on_odom, 5)
        self.create_subscription(Float32MultiArray, 'obstacles', self.on_obstacles, 5)
        self.pub = self.create_publisher(Path, 'plan', 5)
        if self.p['drive_mode'] == 'lane':
            self.create_subscription(Path, 'lane/center', self.on_lane, 5)
        else:
            self.create_subscription(PoseStamped, 'goal_pose', self.on_goal, 5)
            self.create_timer(0.2, self.step)

    def on_map(self, msg):
        self.grid = grid_from_msg(msg)

    def on_odom(self, msg):
        self.pose = odom_to_pose(msg)

    def on_obstacles(self, msg):
        data = np.array(msg.data).reshape(-1, 6)
        # 충분히 오래 지켜봤고 거의 움직이지 않는 물체만 돌아갈 대상으로 본다.
        self.statics = [tuple(d[:3]) for d in data
                        if d[5] >= self.p['static_hits']
                        and math.hypot(d[3], d[4]) < self.p['static_speed']]

    def on_goal(self, msg):
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        self.path = None
        self.get_logger().info(f'새 목적지: ({self.goal[0]:.1f}, {self.goal[1]:.1f})')

    def on_lane(self, msg):
        if self.pose is not None and len(msg.poses) >= 2:
            self.publish(to_map(msg_to_path(msg), self.pose))

    def publish(self, path):
        self.pub.publish(path_to_msg(path, path_yaws(path), 'map',
                                     self.get_clock().now().to_msg()))

    def first_waypoint(self):
        """차 앞쪽에 있는 가장 가까운 경유지."""
        rel = self.route - np.array(self.pose[:2])
        ahead = rel @ np.array([math.cos(self.pose[2]), math.sin(self.pose[2])]) > self.p['waypoint_ahead']
        d = np.where(ahead, np.hypot(rel[:, 0], rel[:, 1]), np.inf)
        return int(d.argmin())

    def blocked(self):
        ahead = self.path[nearest_index(self.path, self.pose):]
        return any(np.hypot(ahead[:, 0] - x, ahead[:, 1] - y).min()
                   < r + self.p['clearance'] - 0.1 for x, y, r in self.statics)

    def step(self):
        if self.grid is None or self.pose is None:
            return
        if self.goal is None and self.route is None:
            return
        reason = None
        if self.path is None:
            reason = '첫 경로'
            if self.goal is None:
                self.next_wp = self.first_waypoint()
        else:
            ahead = self.path[nearest_index(self.path, self.pose):]
            left = arc_lengths(ahead)[-1] if len(ahead) > 1 else 0.0
            if self.goal is None and left < self.p['renew_distance']:
                reason = '다음 경유지'
                self.next_wp = (self.next_wp + 1) % len(self.route)
            elif self.blocked():
                reason = '장애물 회피'
        if reason:
            self.replan(reason)
        if self.path is not None:
            self.publish(self.path)

    def replan(self, reason):
        target = self.goal if self.goal is not None else self.route[self.next_wp]
        start = seconds(self)
        grid = self.grid.with_obstacles(self.statics)
        # 바로 앞 구간은 기존 경로를 유지해 조향이 갑자기 튀지 않게 한다.
        head = np.array([self.pose[:2]])
        if self.path is not None:
            ahead = self.path[nearest_index(self.path, self.pose):]
            head = ahead[arc_lengths(ahead) <= self.p['keep_distance']]
        path = astar(grid, head[-1], target, self.p['clearance'],
                     self.p['wall_comfort'], self.p['wall_weight'])
        if path is None:
            self.get_logger().warn('경로를 찾지 못했습니다.', throttle_duration_sec=2.0)
            # 막힌 옛 경로는 남겨 두어 ACC가 장애물 앞에서 세우게 한다.
            return
        self.path = smooth_path(np.vstack([head, path[1:]]), grid, self.p['clearance'],
                                self.p['smooth_step'], self.p['smooth_iterations'])
        self.get_logger().info(f'{reason}: {arc_lengths(self.path)[-1]:.0f} m 경로 '
                               f'({(seconds(self) - start) * 1000:.0f} ms)')


def main():
    run(Planner)
