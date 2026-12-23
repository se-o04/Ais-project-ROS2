"""카메라 인지: 차선(lane/center), 신호등(traffic_light/*)."""
import math

from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String

from ..core.geometry import path_yaws
from ..core.vision import CameraModel, LaneDetector, detect_traffic_light
from .common import declare, image_to_msg, msg_to_image, path_to_msg, run


class Vision(Node):
    def __init__(self):
        super().__init__('vision')
        p = declare(self, focal=375.0, mount_height=1.5, mount_x=1.5, pitch_deg=5.0,
                    lane_width=3.5, white_threshold=170, lamp_radius=0.4,
                    lane_near=4.5, lane_far=18.0, lane_half_width=4.5, bev_resolution=0.05,
                    lamp_min_area=8.0)
        self.p, self.detector, self.size = p, None, None
        self.create_subscription(Image, 'camera/image_raw', self.on_image,
                                 qos_profile_sensor_data)
        self.lane_pub = self.create_publisher(Path, 'lane/center', 5)
        self.offset_pub = self.create_publisher(Float32, 'lane/offset', 5)
        self.debug_pub = self.create_publisher(Image, 'lane/debug_image', 2)
        self.light_pub = self.create_publisher(String, 'traffic_light/state', 5)
        self.light_dist_pub = self.create_publisher(Float32, 'traffic_light/distance', 5)

    def on_image(self, msg):
        img, p = msg_to_image(msg), self.p
        if self.size != img.shape[:2]:
            self.size = img.shape[:2]
            camera = CameraModel(img.shape[1], img.shape[0], p['focal'], p['mount_height'],
                                 p['mount_x'], math.radians(p['pitch_deg']))
            self.detector = LaneDetector(camera, p['lane_width'], p['white_threshold'],
                                         (p['lane_near'], p['lane_far']),
                                         p['lane_half_width'], p['bev_resolution'])

        lane, debug = self.detector.detect(img)
        if lane is not None:
            path = lane.path()
            self.lane_pub.publish(
                path_to_msg(path, path_yaws(path), 'base_link', msg.header.stamp))
            self.offset_pub.publish(Float32(data=lane.offset))
        if self.debug_pub.get_subscription_count():
            self.debug_pub.publish(image_to_msg(debug, 'camera', msg.header.stamp))

        state, distance = detect_traffic_light(img, p['focal'], p['lamp_radius'],
                                               p['lamp_min_area'])
        # 거리는 카메라가 아니라 차량 기준점에서 잰 값으로 보낸다. 거리를 먼저 보낸다.
        self.light_dist_pub.publish(Float32(data=float(distance + p['mount_x'])))
        self.light_pub.publish(String(data=state))


def main():
    run(Vision)
