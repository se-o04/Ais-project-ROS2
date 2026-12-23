"""시뮬레이터 + 자율주행 노드 + RViz를 한 번에 실행."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

PKG = 'ais_autonomous'


def generate_launch_description():
    share = get_package_share_directory(PKG)
    flags = ('lead_vehicle', 'static_obstacle', 'traffic_light')
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true'),
        *[DeclareLaunchArgument(f, default_value='true') for f in flags],
        Node(package=PKG, executable='simulator_node', name='simulator', output='screen',
             parameters=[{f: ParameterValue(LaunchConfiguration(f), value_type=bool)
                          for f in flags}]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(share, 'launch', 'autonomy.launch.py'))),
        Node(package='rviz2', executable='rviz2', name='rviz2',
             arguments=['-d', os.path.join(share, 'rviz', 'sim.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
