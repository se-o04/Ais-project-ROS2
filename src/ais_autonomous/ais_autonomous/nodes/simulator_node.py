"""가상 도로 시뮬레이터. 실제 차량 드라이버 대신 센서 토픽을 내보낸다."""
import math

import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import Bool
from tf2_ros import StaticTransformBroadcaster

from ..core import world
from ..core.vision import CameraModel
from .common import LATCHED, declare, image_to_msg, run, seconds, yaw_to_quaternion

DT = 0.02
LIDAR_X = 1.0
LIGHT_CYCLE = (('green', 12.0), ('yellow', 3.0), ('red', 10.0))


class Simulator(Node):
    def __init__(self):
        super().__init__('simulator')
        p = declare(self, start_s=5.0, lead_vehicle=True, static_obstacle=True,
                    traffic_light=True, seed=0)
        self.p, self.rng = p, np.random.default_rng(p['seed'])
        self.car = world.BicycleModel(*world.on_track(p['start_s']))
        self.lead_s = p['start_s'] + 30.0  # 앞차: 3 m/s로 가다가 s=80 m에서 빠져나감
        self.cmd, self.cmd_time, self.t = Twist(), -1.0, 0.0
        self.collided = False
        self.camera = CameraModel()
        self.renderer = world.CameraRenderer(self.camera)

        self.scan_pub = self.create_publisher(LaserScan, 'scan', 5)
        self.imu_pub = self.create_publisher(Imu, 'imu', 10)
        self.wheel_pub = self.create_publisher(Odometry, 'odom', 10)
        self.gps_pub = self.create_publisher(PoseWithCovarianceStamped, 'gps/pose', 5)
        self.image_pub = self.create_publisher(Image, 'camera/image_raw', 2)
        self.truth_pub = self.create_publisher(Odometry, 'sim/ground_truth', 10)
        self.hit_pub = self.create_publisher(Bool, 'sim/collision', LATCHED)
        self.map_pub = self.create_publisher(OccupancyGrid, 'map', LATCHED)
        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 5)
        self.publish_map()
        self.publish_static_tf()
        self.create_timer(DT, self.step)
        self.create_timer(0.1, self.publish_scan)
        self.create_timer(0.1, self.publish_image)
        self.create_timer(0.2, self.publish_gps)

    def stamp(self):
        return self.get_clock().now().to_msg()

    def on_cmd(self, msg):
        self.cmd, self.cmd_time = msg, seconds(self)

    def circles(self):
        out = []
        if self.p['lead_vehicle'] and self.lead_s < 80.0:
            out.append((*world.on_track(self.lead_s)[:2], 1.0))
        if self.p['static_obstacle']:
            out.append((*world.on_track(235.0)[:2], 1.0))
        return out

    def light(self):
        if not self.p['traffic_light']:
            return None
        t = self.t % sum(d for _, d in LIGHT_CYCLE)
        for state, duration in LIGHT_CYCLE:
            if t < duration:
                return (*world.on_track(185.0), state)
            t -= duration

    def step(self):
        car = self.car
        self.t += DT
        self.lead_s += 3.0 * DT
        # 명령이 끊기면 정지한다.
        fresh = seconds(self) - self.cmd_time < 0.5
        v = self.cmd.linear.x if fresh else 0.0
        steer = math.atan(car.wheelbase * self.cmd.angular.z / v) if v > 0.1 else car.steer
        car.step(v, steer, DT)
        self.check_collision()

        stamp = self.stamp()
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = stamp, 'odom'
        odom.child_frame_id = 'base_link'
        odom.twist.twist.linear.x = car.v * 1.01 + self.rng.normal(0, 0.03) * (car.v > 0)
        self.wheel_pub.publish(odom)
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = stamp, 'base_link'
        imu.angular_velocity.z = car.yaw_rate + 0.01 + self.rng.normal(0, 0.01)
        self.imu_pub.publish(imu)

        truth = Odometry()
        truth.header.stamp, truth.header.frame_id = stamp, 'map'
        truth.child_frame_id = 'base_link_truth'
        truth.pose.pose.position.x, truth.pose.pose.position.y = car.x, car.y
        truth.pose.pose.orientation = yaw_to_quaternion(car.yaw)
        truth.twist.twist.linear.x = car.v
        truth.twist.twist.angular.z = car.yaw_rate
        self.truth_pub.publish(truth)

    def check_collision(self):
        car, hit = self.car, False
        c, s = math.cos(car.yaw), math.sin(car.yaw)
        # 차체(4.3 x 1.8 m)를 원 세 개로 근사
        for d in (0.0, 1.2, 2.4):
            x, y = car.x + d * c, car.y + d * s
            hit |= bool(abs(world.signed_distance(x, y)) + 0.9 > world.ROAD_HALF)
            hit |= any(math.hypot(x - ox, y - oy) < 0.9 + r for ox, oy, r in self.circles())
        if hit and not self.collided:
            self.get_logger().error(f'충돌! 위치=({car.x:.1f}, {car.y:.1f})')
        self.collided |= hit
        self.hit_pub.publish(Bool(data=self.collided))

    def publish_scan(self):
        car = self.car
        pose = (car.x + LIDAR_X * math.cos(car.yaw), car.y + LIDAR_X * math.sin(car.yaw),
                car.yaw)
        ranges = world.raycast(pose, self.circles())
        ranges = ranges + self.rng.normal(0, 0.02, len(ranges))
        msg = LaserScan(angle_min=-math.pi, angle_max=math.pi - math.radians(1),
                        angle_increment=math.radians(1), scan_time=0.1,
                        range_min=0.1, range_max=40.0,
                        ranges=ranges.astype(np.float32).tolist())
        msg.header.stamp, msg.header.frame_id = self.stamp(), 'laser'
        self.scan_pub.publish(msg)

    def publish_image(self):
        img = self.renderer.render(self.car.pose, self.circles(), self.light())
        self.image_pub.publish(image_to_msg(img, 'camera', self.stamp()))

    def publish_gps(self):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp, msg.header.frame_id = self.stamp(), 'map'
        nx, ny = self.rng.normal(0, 0.3, 2)
        msg.pose.pose.position.x = self.car.x + nx
        msg.pose.pose.position.y = self.car.y + ny
        msg.pose.covariance[0] = msg.pose.covariance[7] = 0.09
        self.gps_pub.publish(msg)

    def publish_map(self):
        occ, origin = world.occupancy()
        msg = OccupancyGrid()
        msg.header.frame_id, msg.header.stamp = 'map', self.stamp()
        msg.info.resolution = 0.5
        msg.info.height, msg.info.width = occ.shape
        msg.info.origin.position.x, msg.info.origin.position.y = origin
        msg.info.origin.orientation.w = 1.0
        msg.data = (occ.astype(np.int8) * 100).ravel().tolist()
        self.map_pub.publish(msg)

    def publish_static_tf(self):
        self.tf = StaticTransformBroadcaster(self)
        out = []
        for name, x, z in (('laser', LIDAR_X, 0.8),
                           ('camera', self.camera.mount_x, self.camera.mount_height)):
            t = TransformStamped()
            t.header.stamp, t.header.frame_id = self.stamp(), 'base_link'
            t.child_frame_id = name
            t.transform.translation.x, t.transform.translation.z = x, z
            t.transform.rotation.w = 1.0
            out.append(t)
        self.tf.sendTransform(out)


def main():
    run(Simulator)
