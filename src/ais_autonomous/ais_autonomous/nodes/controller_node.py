"""경로 추종 제어: plan + 목표 속도 -> cmd_vel_raw."""
import math

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from std_msgs.msg import Float32

from ..core.control import PID, path_speed_limit, pure_pursuit, stanley
from .common import declare, msg_to_path, odom_to_pose, run, seconds

DT = 0.05


class Controller(Node):
    def __init__(self):
        super().__init__('controller')
        p = declare(self, steering='pure_pursuit', wheelbase=2.6, max_steer=0.55,
                    max_accel=1.5, max_decel=3.0, lat_accel=1.5, timeout=1.0,
                    kp=0.5, ki=0.1, kd=0.0, lookahead_min=4.0, lookahead_gain=0.8,
                    stanley_k=1.0, stanley_softening=1.0, curve_decel=1.2,
                    speed_horizon=25.0, ramp_slack=1.0)
        laws = {'pure_pursuit': pure_pursuit, 'stanley': stanley}
        if p['steering'] not in laws:
            raise ValueError('steering은 pure_pursuit 또는 stanley여야 합니다.')
        self.p, self.law = p, laws[p['steering']]
        self.gains = ({'min_lookahead': p['lookahead_min'], 'gain': p['lookahead_gain']}
                      if p['steering'] == 'pure_pursuit' else
                      {'k': p['stanley_k'], 'softening': p['stanley_softening']})
        self.pid = PID(p['kp'], p['ki'], p['kd'], 1.0)
        self.path, self.path_time = None, -math.inf
        self.target, self.target_time = 0.0, -math.inf
        self.pose, self.speed, self.ramp = None, 0.0, 0.0
        self.create_subscription(Path, 'plan', self.on_plan, 5)
        self.create_subscription(Odometry, 'localization/odom', self.on_odom, 5)
        self.create_subscription(Float32, 'behavior/target_speed', self.on_target, 5)
        self.pub = self.create_publisher(Twist, 'cmd_vel_raw', 5)
        self.create_timer(DT, self.step)

    def on_plan(self, msg):
        self.path, self.path_time = msg_to_path(msg), seconds(self)

    def on_odom(self, msg):
        self.pose, self.speed = odom_to_pose(msg), msg.twist.twist.linear.x

    def on_target(self, msg):
        self.target, self.target_time = msg.data, seconds(self)

    def step(self):
        now, p, cmd = seconds(self), self.p, Twist()
        stale = now - min(self.path_time, self.target_time) > p['timeout']
        if self.pose is None or self.path is None or len(self.path) < 2 or stale:
            self.ramp = 0.0
            self.pid.reset()
            self.pub.publish(cmd)
            return
        target = min(self.target, path_speed_limit(self.path, self.pose, self.target,
                                                   p['lat_accel'], p['curve_decel'],
                                                   p['speed_horizon']))
        # 목표 속도를 가감속 한계 안에서 따라간다. AEB 등으로 실제 속도가 크게 떨어지면
        # 거기서부터 다시 올린다.
        start = min(self.ramp, self.speed + p['ramp_slack'])
        self.ramp = max(start - p['max_decel'] * DT, min(start + p['max_accel'] * DT, target))
        if self.ramp < 0.05:
            self.pid.reset()
        else:
            cmd.linear.x = max(0.0, self.ramp + self.pid.update(self.ramp - self.speed, DT))
            steer = self.law(self.path, self.pose, self.speed, p['wheelbase'], **self.gains)
            steer = max(-p['max_steer'], min(p['max_steer'], steer))
            cmd.angular.z = cmd.linear.x * math.tan(steer) / p['wheelbase']
        self.pub.publish(cmd)


def main():
    run(Controller)
