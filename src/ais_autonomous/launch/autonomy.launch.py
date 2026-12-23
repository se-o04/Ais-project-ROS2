"""자율주행 노드만 실행 (실제 차량이나 다른 시뮬레이터에 연결할 때)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = 'ais_autonomous'


def generate_launch_description():
    default = os.path.join(get_package_share_directory(PKG), 'config', 'params.yaml')
    params = LaunchConfiguration('params')

    def node(executable, name, extra=None, **kwargs):
        return Node(package=PKG, executable=executable, name=name, output='screen',
                    parameters=[params] + ([extra] if extra else []), **kwargs)

    return LaunchDescription([
        DeclareLaunchArgument('params', default_value=default),
        DeclareLaunchArgument('drive_mode', default_value='path',
                              description='path(A* 경로) 또는 lane(차선 유지)'),
        DeclareLaunchArgument('yolo', default_value='false'),
        node('localization_node', 'localization'),
        node('vision_node', 'vision'),
        node('obstacle_node', 'obstacles'),
        node('planner_node', 'planner', {'drive_mode': LaunchConfiguration('drive_mode')}),
        node('behavior_node', 'behavior'),
        node('controller_node', 'controller'),
        node('safety_node', 'safety'),
        node('yolo_node', 'yolo', condition=IfCondition(LaunchConfiguration('yolo'))),
    ])
