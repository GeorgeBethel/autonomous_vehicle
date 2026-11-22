import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(
        get_package_share_directory('road_centerline'), 'config', 'params.yaml')
    return LaunchDescription([
        Node(
            package='road_centerline',
            executable='road_centerline_node',
            name='road_centerline',
            parameters=[params],
            output='screen',
        ),
    ])
