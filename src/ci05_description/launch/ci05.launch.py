"""Display, mock control, or explicit read-only-by-default hardware bringup."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    mode = value('mode')
    enabled = value('enable_motion').lower() == 'true'
    if mode == 'display' and enabled:
        raise ValueError('Display mode has no motion driver')
    share = Path(get_package_share_directory('ci05_description'))
    # Keep the on-disk URDF portable for Isaac, resolve its relative meshes for ROS.
    description = (share / 'urdf/ci05.urdf').read_text().replace(
        '../meshes/', (share / 'meshes').as_uri() + '/')
    nodes = [Node(package='robot_state_publisher', executable='robot_state_publisher',
                  parameters=[{'robot_description': description}], output='screen')]
    if mode == 'display':
        nodes.append(Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
                          parameters=[{'zeros.joint2': -1.57079632679,
                                       'zeros.joint4': -1.57079632679,
                                       'zeros.joint5': -1.57079632679}]))
    else:
        config = Path(get_package_share_directory('iimt_ros2_driver')) / 'config/driver.yaml'
        overrides = {'use_mock_hardware': mode == 'mock', 'enable_motion': enabled}
        if mode == 'mock':
            overrides['trajectory_advance_ms'] = 0.0  # No controller transport lag in mock.
        if value('robot_ip').strip():
            overrides['robot_ip'] = value('robot_ip').strip()
        nodes.append(Node(package='iimt_ros2_driver', executable='iimt_ros2_driver',
                          name='iimt_ros2_driver', output='screen',
                          parameters=[str(config), overrides]))
    if value('rviz').lower() == 'true':
        nodes.append(Node(package='rviz2', executable='rviz2',
                          arguments=['-d', str(share / 'rviz/ci05.rviz')]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='display', choices=['display', 'mock', 'hardware']),
        DeclareLaunchArgument('robot_ip', default_value='',
                              description='Optional override; default from driver.yaml'),
        DeclareLaunchArgument('enable_motion', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=setup),
    ])
