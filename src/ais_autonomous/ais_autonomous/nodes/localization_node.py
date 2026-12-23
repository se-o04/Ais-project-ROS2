"""위치 추정: odom + imu + gps/pose -> localization/odom, TF(map -> base_link)."""
import math

from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster

from ..core.localization import EKF
from .common import declare, run, seconds, yaw_to_quaternion


class Localization(Node):
    def __init__(self):
        super().__init__('localization')
        self.p = declare(self, initial_yaw=0.0, default_gps_std=0.5, speed_std=0.2,
                         gyro_std=0.03, gps_gate=25.0)
        self.ekf, self.speed, self.yaw_rate, self.last = None, 0.0, 0.0, None
        self.create_subscription(Odometry, 'odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Imu, 'imu', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, 'gps/pose', self.on_gps, 5)
        self.pub = self.create_publisher(Odometry, 'localization/odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(0.02, self.step)

    def on_odom(self, msg):
        self.speed = msg.twist.twist.linear.x

    def on_imu(self, msg):
        self.yaw_rate = msg.angular_velocity.z

    def on_gps(self, msg):
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        if self.ekf is None:
            self.ekf = EKF(x, y, self.p['initial_yaw'])
            return
        var = msg.pose.covariance[0]
        std = math.sqrt(var) if var > 0 else self.p['default_gps_std']
        if not self.ekf.update_position(x, y, std, self.p['gps_gate']):
            self.get_logger().warn('튀는 GPS 값을 무시했습니다.', throttle_duration_sec=2.0)

    def step(self):
        now = seconds(self)
        dt, self.last = (0.0 if self.last is None else now - self.last), now
        if self.ekf is None:
            return
        self.ekf.predict(self.speed, self.yaw_rate, min(dt, 0.2),
                        self.p['speed_std'], self.p['gyro_std'])
        x, y, yaw = self.ekf.pose
        msg = Odometry()
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), 'map'
        msg.child_frame_id = 'base_link'
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation = yaw_to_quaternion(yaw)
        msg.twist.twist.linear.x = self.speed
        msg.twist.twist.angular.z = self.yaw_rate - float(self.ekf.x[3])
        self.pub.publish(msg)
        t = TransformStamped(header=msg.header, child_frame_id='base_link')
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation = msg.pose.pose.orientation
        self.tf.sendTransform(t)


def main():
    run(Localization)
