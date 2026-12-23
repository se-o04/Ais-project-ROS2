"""라이다 장애물 추적: scan -> obstacles.

obstacles는 Float32MultiArray이며 장애물마다 [x, y, 반지름, vx, vy, 추적 횟수] 6개 값이다.
"""
import numpy as np
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from ..core.geometry import to_map
from ..core.perception import Tracker, cluster, scan_to_points
from ..core.planning import GridMap
from .common import LATCHED, declare, odom_to_pose, run, seconds


def grid_from_msg(msg):
    data = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
    o = msg.info.origin.position
    return GridMap(data >= 50, msg.info.resolution, (o.x, o.y))


class Obstacles(Node):
    def __init__(self):
        super().__init__('obstacles')
        self.p = declare(self, lidar_x=1.0, wall_margin=1.3, max_range=35.0,
                         cluster_gap=0.9,
                         cluster_min_points=3, track_gate=2.0, track_alpha=0.5,
                         track_beta=0.15, track_timeout=0.6, track_min_hits=3)
        p = self.p
        self.grid, self.pose = None, None
        self.tracker = Tracker(p['track_gate'], p['track_alpha'], p['track_beta'],
                               p['track_timeout'], p['track_min_hits'])
        self.create_subscription(OccupancyGrid, 'map', self.on_map, LATCHED)
        self.create_subscription(Odometry, 'localization/odom', self.on_odom, 5)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(Float32MultiArray, 'obstacles', 5)
        self.marker_pub = self.create_publisher(MarkerArray, 'obstacles/markers', 5)

    def on_map(self, msg):
        self.grid = grid_from_msg(msg)

    def on_odom(self, msg):
        self.pose = odom_to_pose(msg)

    def on_scan(self, msg):
        if self.pose is None or self.grid is None:
            return
        pts = scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                             min(msg.range_max, self.p['max_range']), self.p['lidar_x'])
        pts = to_map(pts, self.pose)
        # 지도에 이미 있는 벽에서 나온 점은 뺀다.
        pts = pts[self.grid.distance_at(pts) > self.p['wall_margin']]
        tracks = self.tracker.update(cluster(pts, self.p['cluster_gap'], self.p['cluster_min_points']), seconds(self))
        out = Float32MultiArray()
        for t in tracks:
            out.data.extend([t.x, t.y, t.radius, t.vx, t.vy, float(t.hits)])
        self.pub.publish(out)
        self.publish_markers(tracks)

    def publish_markers(self, tracks):
        arr = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
        for t in tracks:
            m = Marker(ns='obstacles', id=t.id, type=Marker.CYLINDER)
            m.header.frame_id, m.header.stamp = 'map', self.get_clock().now().to_msg()
            m.pose.position.x, m.pose.position.y, m.pose.position.z = t.x, t.y, 0.75
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 2.0 * t.radius
            m.scale.z = 1.5
            m.color.r, m.color.g, m.color.a = 1.0, 0.4, 0.8
            arr.markers.append(m)
        self.marker_pub.publish(arr)


def main():
    run(Obstacles)
