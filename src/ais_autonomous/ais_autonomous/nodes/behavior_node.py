"""행동 결정: 신호등, 앞차, 보행자를 보고 목표 속도를 정한다."""
import math

import numpy as np
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, String
from vision_msgs.msg import Detection2DArray

from ..core.behavior import BehaviorPlanner, find_lead, passes_close
from .common import declare, msg_to_path, odom_to_pose, run, seconds

DT = 0.1


class Behavior(Node):
    def __init__(self):
        super().__init__('behavior')
        p = declare(self, cruise_speed=6.0, light_stop_distance=11.0, plan_timeout=1.0,
                    person_speed=2.0, avoid_speed=3.0, person_min_height=80.0,
                    half_width=1.2, front_overhang=3.3, lead_horizon=40.0, avoid_extra=1.5,
                    comfort_decel=1.5, max_decel=3.0, person_memory=1.0,
                    light_memory=1.0, time_gap=1.5, min_gap=3.0, acc_gain=0.4)
        self.p = p
        self.planner = BehaviorPlanner(p['cruise_speed'], p['light_stop_distance'],
                                       person_speed=p['person_speed'],
                                       avoid_speed=p['avoid_speed'],
                                       comfort_decel=p['comfort_decel'],
                                       max_decel=p['max_decel'],
                                       light_memory=p['light_memory'],
                                       time_gap=p['time_gap'], min_gap=p['min_gap'],
                                       acc_gain=p['acc_gain'])
        self.path, self.path_time = None, -math.inf
        self.pose, self.speed, self.obstacles = None, 0.0, []
        self.light, self.light_distance = ('none', math.inf), math.inf
        self.person_time, self.state = -math.inf, None
        self.create_subscription(Path, 'plan', self.on_plan, 5)
        self.create_subscription(Odometry, 'localization/odom', self.on_odom, 5)
        self.create_subscription(Float32MultiArray, 'obstacles', self.on_obstacles, 5)
        self.create_subscription(Float32, 'traffic_light/distance', self.on_distance, 5)
        self.create_subscription(String, 'traffic_light/state', self.on_light, 5)
        self.create_subscription(Detection2DArray, 'detections', self.on_detections, 5)
        self.state_pub = self.create_publisher(String, 'behavior/state', 5)
        self.speed_pub = self.create_publisher(Float32, 'behavior/target_speed', 5)
        self.create_timer(DT, self.step)

    def on_plan(self, msg):
        self.path, self.path_time = msg_to_path(msg), seconds(self)

    def on_odom(self, msg):
        self.pose, self.speed = odom_to_pose(msg), msg.twist.twist.linear.x

    def on_obstacles(self, msg):
        self.obstacles = np.array(msg.data).reshape(-1, 6)[:, :5].tolist()

    def on_distance(self, msg):
        self.light_distance = msg.data

    def on_light(self, msg):
        self.light = (msg.data, self.light_distance)

    def on_detections(self, msg):
        for d in msg.detections:
            if d.results and d.results[0].hypothesis.class_id == 'person' \
                    and d.bbox.size_y >= self.p['person_min_height']:
                self.person_time = seconds(self)

    def step(self):
        now = seconds(self)
        ok = (self.pose is not None and self.path is not None and len(self.path) > 1
              and now - self.path_time < self.p['plan_timeout'])
        lead = find_lead(self.path, self.pose, self.obstacles, self.p['front_overhang'],
                         self.p['half_width'], self.p['lead_horizon']) if ok else None
        close = ok and passes_close(self.path, self.pose, self.obstacles,
                                    self.p['half_width'], self.p['avoid_extra'])
        state, speed = self.planner.update(ok, self.speed, lead, self.light,
                                           now - self.person_time < self.p['person_memory'], DT, now, close)
        # 같은 검출을 두 번 쓰지 않도록 비운다. 놓친 동안은 planner가 기억한다.
        self.light = ('none', math.inf)
        if state != self.state:
            self.get_logger().info(f'{self.state} -> {state}')
            self.state = state
        self.state_pub.publish(String(data=state))
        self.speed_pub.publish(Float32(data=float(speed)))


def main():
    run(Behavior)
