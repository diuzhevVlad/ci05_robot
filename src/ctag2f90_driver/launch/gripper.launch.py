"""Standalone gripper driver: hardware by default, movement disabled."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = Path(get_package_share_directory('ctag2f90_driver')) / 'config/driver.yaml'
    return LaunchDescription([
        DeclareLaunchArgument('use_mock_hardware', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('enable_motion', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('allow_retarget', default_value='false', choices=['true', 'false']),
        Node(package='ctag2f90_driver', executable='ctag2f90_node', name='ctag2f90_driver',
             output='screen', parameters=[str(config), {
                 k: ParameterValue(LaunchConfiguration(k), value_type=bool)
                 for k in ['use_mock_hardware', 'enable_motion', 'allow_retarget']}]),
    ])
