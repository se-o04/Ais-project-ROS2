"""노드들이 함께 쓰는 ROS 메시지 변환 함수."""
import array
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def run(node_class):
    """노드를 실행하고 Ctrl+C로 깔끔하게 끝낸다."""
    rclpy.init()
    node = None
    try:
        node = node_class()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # 종료 신호를 받은 뒤 publish가 실패하는 것은 정상이다.
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def declare(node, **defaults):
    """파라미터를 선언하고 값을 한꺼번에 돌려준다."""
    return {k: node.declare_parameter(k, v).value for k, v in defaults.items()}


def seconds(node):
    return node.get_clock().now().nanoseconds * 1e-9


def yaw_to_quaternion(yaw):
    return Quaternion(z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))


def quaternion_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def odom_to_pose(msg):
    p = msg.pose.pose
    return p.position.x, p.position.y, quaternion_to_yaw(p.orientation)


def path_to_msg(path, yaws, frame, stamp):
    msg = Path()
    msg.header.frame_id, msg.header.stamp = frame, stamp
    for (x, y), yaw in zip(path, yaws):
        p = PoseStamped(header=msg.header)
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation = yaw_to_quaternion(float(yaw))
        msg.poses.append(p)
    return msg


def msg_to_path(msg):
    return np.array([(p.pose.position.x, p.pose.position.y)
                     for p in msg.poses], dtype=float).reshape(-1, 2)


def image_to_msg(img, frame, stamp):
    msg = Image(height=img.shape[0], width=img.shape[1], encoding='bgr8',
                step=img.shape[1] * 3)
    msg.header.frame_id, msg.header.stamp = frame, stamp
    msg.data = array.array('B', np.ascontiguousarray(img).tobytes())
    return msg


def msg_to_image(msg):
    """bgr8 / rgb8 이미지를 OpenCV(BGR) 배열로 바꾼다."""
    if msg.encoding not in ('bgr8', 'rgb8'):
        raise ValueError(f'지원하지 않는 이미지 형식: {msg.encoding}')
    raw = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = raw[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return img[:, :, ::-1].copy() if msg.encoding == 'rgb8' else img
