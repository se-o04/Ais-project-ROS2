"""긴급 제동(AEB): cmd_vel_raw를 검사해 cmd_vel로 내보내는 마지막 관문.

지도, 위치 추정, 인지 노드가 틀려도 라이다 원본만으로 판단한다.
"""
import math

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

from ..core.behavior import EmergencyBrake, corridor_distance
from ..core.perception import scan_to_points
from .common import declare, run, seconds


class Safety(Node):
    def __init__(self):
        super().__init__('safety')
        p = declare(self, lidar_x=1.0, half_width=1.1, front_overhang=3.3, decel=5.0,
                    margin=1.0, timeout=0.5, reaction=0.25,
                    release_time=1.0, check_range=30.0)
        self.p, self.aeb = p, EmergencyBrake(p['decel'], p['reaction'], p['margin'],
                                                  p['release_time'])
        self.points, self.scan_time = None, -math.inf
        self.cmd, self.cmd_time, self.speed = Twist(), -math.inf, 0.0
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, 'odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Twist, 'cmd_vel_raw', self.on_cmd, 5)
        self.pub = self.create_publisher(Twist, 'cmd_vel', 5)
        self.state_pub = self.create_publisher(Bool, 'safety/emergency', 5)
        self.create_timer(0.05, self.step)

    def on_scan(self, msg):
        self.points = scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment,
                                     msg.range_min, msg.range_max, self.p['lidar_x'])
        self.scan_time = seconds(self)

    def on_odom(self, msg):
        self.speed = msg.twist.twist.linear.x

    def on_cmd(self, msg):
        self.cmd, self.cmd_time = msg, seconds(self)

    def step(self):
        now, out = seconds(self), Twist()
        if now - self.scan_time > self.p['timeout'] or now - self.cmd_time > self.p['timeout']:
            self.get_logger().warn('라이다 또는 제어 명령이 끊겨 정지합니다.',
                                   throttle_duration_sec=2.0)
            self.pub.publish(out)
            return
        v = self.cmd.linear.x
        curvature = self.cmd.angular.z / v if v > 0.1 else 0.0
        distance = corridor_distance(self.points, curvature, self.p['half_width'],
                                     self.p['front_overhang'], self.p['check_range'])
        before = self.aeb.active
        if self.aeb.update(distance, max(0.0, self.speed), now):
            if not before:
                self.get_logger().warn(f'긴급 제동! 전방 {distance:.1f} m, '
                                       f'속도 {self.speed:.1f} m/s')
        else:
            out = self.cmd
        self.pub.publish(out)
        self.state_pub.publish(Bool(data=self.aeb.active))


def main():
    run(Safety)
